# /// script
# requires-python = ">=3.10"
# dependencies = ["mujoco>=3.2", "numpy", "matplotlib", "mcap>=1.1", "usd-core"]
# ///
"""
antioch_api.py: test a task, in an environment from the photo, under adverse scenarios, on Antioch (Isaac Sim).

    from antioch_api import run_adverse_scenarios
    report = run_adverse_scenarios(environment, task, adverse, label="bench-r1")

INPUTS (dicts, or paths to JSON files). Units: metres, degrees, kg.

1. environment  (from the image-processing back end): a USD file (.usda/.usd/.usdc, converted by usd_import.py)
   or JSON like this:
   {"frame": "table",                                   # any frame; just say where the robot base is in it
    "robot_base": {"xy": [0.0, 0.0], "yaw_deg": 0},     # robot's x axis points along yaw_deg
    "objects": [
      {"name": "tube", "shape": "box", "size": [0.115, 0.016, 0.016], "xy": [0.21, 0.02], "yaw_deg": 0,
       "mass_kg": 0.035, "friction": 0.8, "movable": true},
      {"name": "mug", "shape": "cylinder", "radius": 0.04, "height": 0.09, "xy": [0.15, -0.12], ...},
      {"name": "ball", "shape": "sphere", "radius": 0.02, ...},
      {"name": "rack", "shape": "box", "size": [...], "xy": [...], "movable": false}]}

2. task  (the defined scenario), or "auto" to take it from the USD tags (see usd_import.py). The goal can also be
   another object or a USD marker: "goal": {"object": "tray"} places it on top of the tray, at the tray's angle.
   {"name": "put the tube in the tray",
    "steps": [{"type": "pick_place", "object": "tube", "goal": {"xy": [0.12, 0.17], "yaw_deg": 45},
               "tolerance": {"pos_m": 0.008, "yaw_deg": 12}}],
    "checks": [...]}   # optional: lifted / at_pose / undisturbed / upright (see nines_core.py); default is sensible

3. adverse  (from the adverse-scenario algorithm): a list of cases. Every field is optional.
   [{"id": "steep-and-slippery", "weight": 0.02,          # weight = p/q importance weight, default 1
     "objects": {"tube": {"dx": 0.01, "dy": -0.005,       # object is off from where the photo says (m)
                          "dyaw_deg": 80,                 # ... and rotated (deg)
                          "mass_kg": 0.06, "friction": 0.35}},   # absolute physics values
     "camera": {"dx": 0.006, "dy": -0.009, "dz": 0, "dyaw_deg": 8}}]  # what the robot's perception gets wrong
   Positions and offsets in a case are in the ENVIRONMENT's frame, like everything else from the photo.
   A case may instead give absolute object poses (x, y, yaw_deg), also in the environment's frame.

OUTPUT: a report dict (also saved as outputs/antioch_api/<label>/report.json):
   {"label", "backend", "run_id", "summary": {cases, passed, failed, p_fail (weighted), se, ...},
    "cases": [{"id", "weight", "passed", "failed_checks", "margins", "score", "mujoco_predicted",
               "objects_final"}], "mcap": [...]}            # score >= 1 means failed; margins per check

COMMAND LINE:
   uv run nines/antioch_api.py ENV.json TASK.json ADVERSE.json                      # Antioch (Isaac)
   uv run nines/antioch_api.py ENV.json TASK.json ADVERSE.json --watch              # ... and stream it live
   uv run nines/antioch_api.py ENV.json TASK.json ADVERSE.json --backend mujoco     # local dry run
   uv run nines/antioch_api.py ENV.json TASK.json ADVERSE.json --view               # watch locally in 3D

Lives in nines/ inside the Antioch repo, next to nines_core.py and so101_pick.py. Needs mujoco_menagerie/ at the
repo root and sim/nines_task.py in the repo. Run everything from the repo root.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import subprocess
import time
from pathlib import Path

import mujoco
import numpy as np

try:
    from . import nines_core as core
    from . import so101_pick as sp
except ImportError:
    import nines_core as core
    import so101_pick as sp

REACH_M = 0.42  # beyond this from the base, the SO-101 can't reach the table


def resolve_task(task, env):
    """`task` can be a dict/JSON path, or None / "auto" to use the task tagged in the USD (nines:role)."""
    if task in (None, "auto", "usd"):
        if not env.get("task"):
            raise ValueError("no task given and none tagged in the environment (nines:role target/goal)")
        print(f"[task] from the environment: {env['task']}")
        return copy.deepcopy(env["task"])
    return core.load(task)


def load_environment(environment, robot_base=None) -> dict:
    """JSON dict/path as-is; a USD file is converted with usd_import.py (notes are printed)."""
    if isinstance(environment, (str, Path)) and str(environment).lower().endswith((".usd", ".usda", ".usdc")):
        try:
            from . import usd_import
        except ImportError:
            import usd_import
        env, notes = usd_import.environment_from_usd(environment, robot_base=robot_base)
        print(f"[usd] {environment}: {len(env['objects'])} objects, robot base {env['robot_base']}")
        for n in notes:
            print(f"[usd]   {n}")
        out = Path(str(environment)).with_suffix(".environment.json")
        out.write_text(json.dumps(env, indent=2))
        print(f"[usd]   converted environment saved as {out} (check it once)")
        return env
    return core.load(environment)


def default_repo() -> str:
    """The Antioch repo: this repo (nines/ sits inside it), the current folder, or ./alloy-hackathon."""
    for cand in (Path(__file__).resolve().parent.parent, Path("."), Path("alloy-hackathon")):
        if (cand / "sim" / "nines_task.py").exists():
            return str(cand)
    return "alloy-hackathon"


# ---------------------------------------------------------------- the API
def run_adverse_scenarios(environment, task, adverse, label=None, backend="antioch", include_nominal=True,
                          theta=None, repo=None, watch=False, session=None, alloy_dir="alloy_upload",
                          model_path=sp.DEFAULT_MODEL, verbose=True, robot_base=None) -> dict:
    """Run `task` in `environment` once per adverse case (plus the nominal world) and check every outcome."""
    env, cases = load_environment(environment, robot_base), _load_list(adverse)
    task = resolve_task(task, env)
    label = re.sub(r"[^A-Za-z0-9_-]", "-", label or f"adverse-{time.strftime('%H%M%S')}")
    scene, task_r, warnings, tf = to_robot_frame(env, task)
    if include_nominal and not any(c.get("id") == "nominal" for c in cases):
        cases = [{"id": "nominal", "weight": 1.0}] + cases
    worlds = [case_to_world(scene, c, tf) for c in cases]
    for w in warnings:
        print(f"[warning] {w}")

    model = core.build_model(scene, model_path)
    data = mujoco.MjData(model)
    kin = core.make_kin(model, model_path)
    trials = []
    for i, (c, w) in enumerate(zip(cases, worlds)):
        obs = core.apply_world(model, data, scene, w)
        trials.append({"id": i, "case": c.get("id", f"case-{i}"), "weight": float(c.get("weight", 1.0)),
                       "world": w, "start_q": [*map(float, core.HOME), core.GRIP_OPEN],
                       "waypoints": core.plan(kin, scene, task_r, obs, theta)})

    started = time.time()
    predicted = _run_mujoco(model, data, scene, task_r, trials)  # MuJoCo's prediction, kept for comparison
    run_id = None
    if backend == "mujoco":
        measured = predicted
    elif backend == "antioch":
        measured, run_id = _run_antioch(scene, trials, model, label, repo or default_repo(), watch, session)
    else:
        raise ValueError("backend must be 'antioch' or 'mujoco'")

    rows = []
    for tr in trials:
        meas, trace = measured[tr["id"]]
        v = core.evaluate(scene, task_r, meas)
        rows.append({"id": tr["case"], "trial": tr["id"], "weight": tr["weight"], "passed": v["passed"],
                     "failed_checks": [c for c, ok in v["checks"].items() if not ok], "checks": v["checks"],
                     "margins": v["margins"], "score": v["score"],
                     "mujoco_predicted": core.evaluate(scene, task_r, predicted[tr["id"]][0])["passed"],
                     "objects_final": {n: [round(x, 4) for x in m["final"]] for n, m in meas.items()},
                     "world": tr["world"], "trace": trace})
    report = {"label": label, "backend": backend, "run_id": run_id, "task": task.get("name"),
              "seconds": round(time.time() - started, 1), "warnings": warnings, "summary": _summary(rows)}
    out = Path("outputs") / "antioch_api" / label
    out.mkdir(parents=True, exist_ok=True)
    try:
        report["mcap"] = export_mcap(rows, Path(alloy_dir) / label, label, backend, task.get("name"))
    except ImportError:
        report["mcap"] = []
    report["cases"] = [{k: v for k, v in r.items() if k != "trace"} for r in rows]
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float))
    if verbose:
        _print(report)
    return report


# ---------------------------------------------------------------- inputs
def _load_list(x):
    x = json.loads(Path(x).read_text()) if isinstance(x, (str, Path)) else copy.deepcopy(x)
    return x["cases"] if isinstance(x, dict) else list(x)


def to_robot_frame(env: dict, task: dict):
    """Re-express the environment and task in the robot's frame, and sanity-check them."""
    base = env.get("robot_base", {"xy": [0, 0], "yaw_deg": 0})
    bx, by = base.get("xy", [0, 0])
    a = math.radians(base.get("yaw_deg", 0))
    c, s = math.cos(a), math.sin(a)

    def xy(p):
        dx, dy = p[0] - bx, p[1] - by
        return [c * dx + s * dy, -s * dx + c * dy]

    def yaw(deg):
        return None if deg is None else deg - base.get("yaw_deg", 0)

    def vec(d):  # an offset (not a point): rotate only
        return [c * d[0] + s * d[1], -s * d[0] + c * d[1]]

    warnings, names = [], set()
    scene = {"objects": [], "uncertainty": env.get("uncertainty", {})}
    for o in env["objects"]:
        o = copy.deepcopy(o)
        if o["name"] in names:
            raise ValueError(f"two objects called {o['name']}")
        names.add(o["name"])
        if o["shape"] not in ("box", "cylinder", "sphere"):
            raise ValueError(f"{o['name']}: shape must be box, cylinder or sphere")
        dims = o.get("size", []) + [o.get("radius", 1), o.get("height", 1)]
        if min(dims) <= 0 or max(dims) > 1:
            raise ValueError(f"{o['name']}: sizes must be in metres (0 < size <= 1)")
        o["xy"], o["yaw_deg"] = xy(o["xy"]), yaw(o.get("yaw_deg", 0.0))
        o.setdefault("mass_kg", 0.05)
        o.setdefault("friction", 0.8)
        scene["objects"].append(o)
    task = copy.deepcopy(task)
    by_name = {o["name"]: o for o in env["objects"]}
    markers = env.get("markers", {})
    for st in task["steps"]:
        if st["object"] not in names:
            raise ValueError(f"task step uses unknown object {st['object']}")
        g = st["goal"]
        ref = g.get("object") or g.get("marker")
        if ref:  # goal = on top of another object (e.g. a tray) or at a marker from the USD
            src = by_name.get(ref) or markers.get(ref)
            if src is None:
                raise ValueError(f"goal refers to unknown object/marker {ref}")
            g.setdefault("xy", src["xy"])
            g.setdefault("yaw_deg", src.get("yaw_deg"))
            if ref in by_name:
                top = {"box": lambda: src["size"][2], "cylinder": lambda: src["height"],
                       "sphere": lambda: 2 * src["radius"]}[src["shape"]]()
                g.setdefault("surface_z", top)
        g["xy"] = xy(g["xy"])
        g["yaw_deg"] = yaw(g.get("yaw_deg"))
        obj = next(o for o in scene["objects"] if o["name"] == st["object"])
        for what, p in (("object", obj["xy"]), ("goal", st["goal"]["xy"])):
            r = math.hypot(*p)
            if r > REACH_M or p[0] < 0.05:
                warnings.append(f"{st['object']} {what} at {r:.2f} m / x={p[0]:.2f} m may be out of the arm's reach")
        if obj["shape"] == "box" and min(obj["size"][:2]) > 0.09:
            warnings.append(f"{obj['name']} is wider than the gripper opens (9 cm)")
    for c in task.get("checks", []):
        if "xy" in c:
            c["xy"] = xy(c["xy"])
        if c.get("yaw_deg") is not None:
            c["yaw_deg"] = yaw(c["yaw_deg"])
    return scene, task, warnings, {"xy": xy, "yaw": yaw, "vec": vec}


def case_to_world(scene: dict, case: dict, tf: dict) -> dict:
    """Nominal world from the photo (perfect perception), with the case's changes applied (env frame -> robot)."""
    w = {"seed": case.get("id"), "objects": {}, "camera": {"dx": 0.0, "dy": 0.0, "dz": 0.0, "dyaw_deg": 0.0}}
    for o in scene["objects"]:
        w["objects"][o["name"]] = {"x": o["xy"][0], "y": o["xy"][1], "yaw_deg": o["yaw_deg"],
                                   "mass_kg": o["mass_kg"], "friction": o["friction"]}
    for name, ch in case.get("objects", {}).items():
        if name not in w["objects"]:
            raise ValueError(f"case {case.get('id')}: unknown object {name}")
        wo = w["objects"][name]
        if "x" in ch or "y" in ch:  # absolute position, environment frame
            env_xy = [ch.get("x"), ch.get("y")]
            if None in env_xy:
                raise ValueError(f"case {case.get('id')}: give both x and y for {name}")
            wo["x"], wo["y"] = tf["xy"](env_xy)
        if "yaw_deg" in ch:
            wo["yaw_deg"] = tf["yaw"](float(ch["yaw_deg"]))
        for k in ("mass_kg", "friction"):
            if k in ch:
                wo[k] = float(ch[k])
        dx, dy = tf["vec"]([float(ch.get("dx", 0.0)), float(ch.get("dy", 0.0))])
        wo["x"] += dx
        wo["y"] += dy
        wo["yaw_deg"] += float(ch.get("dyaw_deg", 0.0))
    cam = case.get("camera", {})
    w["camera"]["dx"], w["camera"]["dy"] = tf["vec"]([float(cam.get("dx", 0.0)), float(cam.get("dy", 0.0))])
    w["camera"]["dz"] = float(cam.get("dz", 0.0))
    w["camera"]["dyaw_deg"] = float(cam.get("dyaw_deg", 0.0))
    return w


# ---------------------------------------------------------------- backends
def _run_mujoco(model, data, scene, task, trials) -> dict:
    out = {}
    for tr in trials:
        core.apply_world(model, data, scene, tr["world"])
        out[tr["id"]] = core.run_mujoco(model, data, scene, tr["waypoints"])
    return out


def _run_antioch(scene, trials, model, label, repo, watch, session):
    repo = Path(repo)
    if not (repo / "sim" / "nines_task.py").exists():
        raise SystemExit(f"No sim/nines_task.py in {repo.resolve()}: copy it there or pass --repo")
    batch_rel = f"sim/batches/{label}.json"
    batch = {"format": "nines-task-batch-v1", "objects": scene["objects"],
             "gripper_range_mujoco": [float(v) for v in model.jnt_range[model.joint("gripper").id]],
             "trials": [{k: t[k] for k in ("id", "world", "start_q", "waypoints")} for t in trials]}
    if Path("frame.json").exists():  # from nines_port.py kin-compare, if Isaac's base frame differs
        batch["frame"] = json.loads(Path("frame.json").read_text())
    (repo / batch_rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / batch_rel).write_text(json.dumps(batch))
    frames = len(trials) if watch else 0  # rendering makes the run visible in Mission Control (and slower)
    cmd = ["uv", "run", "antioch", "scenario", "run", "task_batch", "--json",
           "--stream" if watch else "--no-stream", "--set", f"batch={batch_rel}", "--set", f"frames={min(frames, 20)}"]
    if session:
        cmd += ["--session", session]
    print(f"[antioch] {len(trials)} cases -> {' '.join(cmd)}")
    if watch:
        print("[antioch] open the console -> Mission Control -> Sessions -> Connect to watch it live")
    print("[antioch] waiting for the run to finish...")
    res = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
    run_id = _find_run_id(res.stdout) or _find_run_id(res.stderr)
    if res.returncode != 0 or not run_id:
        print(res.stdout[-3000:], res.stderr[-3000:], sep="\n")
        raise SystemExit("Antioch run failed or no run id. Try: uv run antioch scenario logs RUN_ID")
    dest = Path("outputs") / "nines" / run_id
    subprocess.run(["uv", "run", "antioch", "scenario", "download", run_id, "--output", str(dest)],
                   cwd=repo, check=True)
    rows = {r["id"]: r["objects"] for r in _read_jsonl(_find(repo / dest, "trials.jsonl"))}
    traces: dict[int, list] = {}
    tf = _find(repo / dest, "traces.jsonl", required=False)
    for row in _read_jsonl(tf) if tf else []:
        traces.setdefault(row.pop("id"), []).append(row)
    missing = [t["id"] for t in trials if t["id"] not in rows]
    if missing:
        raise SystemExit(f"Antioch returned no result for trials {missing}")
    return {t["id"]: (rows[t["id"]], traces.get(t["id"], [])) for t in trials}, run_id


def _find_run_id(text):
    def walk(obj, path=()):
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield path + (k,), v
                yield from walk(v, path + (k,))
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                yield from walk(v, path + (i,))

    for chunk in [text, *(text or "").splitlines()]:
        try:
            data = json.loads(chunk)
        except (json.JSONDecodeError, TypeError):
            continue
        items = [(p, v) for p, v in walk(data) if isinstance(v, str) and len(v) > 8]
        for wanted in (lambda p: p[-1] in ("scenario_run_id", "run_id"),
                       lambda p: "runs" in p and p[-1] == "id",
                       lambda p: p[-1] == "id" and "invocation" not in "".join(map(str, p))):
            hits = [v for p, v in items if wanted(p)]
            if hits:
                return hits[0]
    found = re.findall(r"\b[a-z]{2,6}_[A-Za-z0-9]{10,}\b", text or "")
    return found[-1] if found else None


def _find(folder, name, required=True):
    hits = sorted(Path(folder).rglob(name), key=lambda p: p.stat().st_mtime) if Path(folder).exists() else []
    if not hits and required:
        raise SystemExit(f"No {name} under {folder}")
    return hits[-1] if hits else None


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------- results
def _summary(rows) -> dict:
    w = np.array([r["weight"] for r in rows], dtype=float)
    fail = np.array([0.0 if r["passed"] else 1.0 for r in rows])
    n = len(rows)
    p = float(np.mean(w * fail))
    se = float(np.std(w * fail, ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    by_check = {}
    for r in rows:
        for c in r["failed_checks"]:
            by_check[c] = by_check.get(c, 0) + 1
    return {"cases": n, "passed": int(n - fail.sum()), "failed": int(fail.sum()),
            "p_fail_weighted": p, "se": se, "failures_by_check": by_check,
            "agree_with_mujoco": int(sum(r["passed"] == r["mujoco_predicted"] for r in rows)),
            "worst_case": max(rows, key=lambda r: r["score"])["id"] if rows else None}


def _print(rep) -> None:
    s = rep["summary"]
    print(f"\n=== {rep['label']}  '{rep['task']}'  backend={rep['backend']}  run={rep['run_id']}  ({rep['seconds']} s) ===")
    for r in rep["cases"]:
        worst = max(r["margins"], key=r["margins"].get) if r["margins"] else "-"
        mark = "PASS" if r["passed"] else "FAIL"
        pred = "" if r["mujoco_predicted"] == r["passed"] else "   (MuJoCo predicted the opposite)"
        print(f"  {mark}  {r['id']:<26} score {r['score']:5.2f}  worst: {worst:<24}"
              f"{'  failed: ' + ', '.join(r['failed_checks']) if r['failed_checks'] else ''}{pred}")
    print(f"{s['passed']}/{s['cases']} passed. Weighted failure rate {s['p_fail_weighted']:.4f} +/- {s['se']:.4f}. "
          f"Worst case: {s['worst_case']}.  Isaac/MuJoCo agreement {s['agree_with_mujoco']}/{s['cases']}")
    print(f"Report: outputs/antioch_api/{rep['label']}/report.json"
          + (f"   Alloy: {len(rep['mcap'])} MCAP files in {Path(rep['mcap'][0]).parent}" if rep.get("mcap") else ""))


def export_mcap(rows, folder: Path, label, backend, task_name) -> list[str]:
    """One MCAP per case for Alloy: joint states, object poses, phase events and the verdict."""
    from mcap.writer import Writer

    folder.mkdir(parents=True, exist_ok=True)
    joints = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    t0, paths = time.time_ns(), []
    for k, r in enumerate(rows):
        verdict = "PASS" if r["passed"] else "FAIL_" + "+".join(c.replace(":", "-") for c in r["failed_checks"])
        path = folder / f"{label}_{re.sub(r'[^A-Za-z0-9_-]', '-', str(r['id']))}_{verdict}.mcap"
        base = t0 + k * 30_000_000_000
        with open(path, "wb") as f:
            w = Writer(f)
            w.start(profile="", library="antioch_api")
            ch = {}

            def channel(topic, schema):
                sid = w.register_schema(name=schema, encoding="jsonschema", data=b'{"type": "object"}')
                ch[topic] = w.register_channel(topic=topic, message_encoding="json", schema_id=sid)

            def put(topic, t_ns, msg):
                w.add_message(channel_id=ch[topic], log_time=t_ns, publish_time=t_ns, sequence=0,
                              data=json.dumps(msg, default=float).encode())

            def log(t_ns, level, text):
                put("/events", t_ns, {"timestamp": {"sec": t_ns // 10**9, "nsec": t_ns % 10**9}, "level": level,
                                      "message": text, "name": "antioch_api", "file": "", "line": 0})

            channel("/case", "nines.Case")
            channel("/events", "foxglove.Log")
            channel("/so101/joint_states", "nines.JointState")
            names = sorted({n for row in r["trace"] for n in row.get("objects", {})})
            for n in names:
                channel(f"/objects/{n}/pose", "foxglove.PoseInFrame")
            put("/case", base, {k: r[k] for k in ("id", "weight", "passed", "checks", "margins", "score",
                                                  "mujoco_predicted", "world")} | {"label": label, "backend": backend,
                                                                                    "task": task_name})
            log(base, 2, f"case {r['id']} ({task_name}) on {backend}")
            last, t_end = None, base
            for row in r["trace"]:
                t_ns = base + int(row["t"] * 1e9)
                t_end = t_ns
                put("/so101/joint_states", t_ns, {"name": joints, "position": row["q"], "target": row["target"]})
                for n, (x, y, z, yaw, _tilt) in row.get("objects", {}).items():
                    a = math.radians(yaw)
                    put(f"/objects/{n}/pose", t_ns, {"timestamp": {"sec": t_ns // 10**9, "nsec": t_ns % 10**9},
                                                     "frame_id": "robot_base", "pose": {
                                                         "position": {"x": x, "y": y, "z": z},
                                                         "orientation": {"x": 0, "y": 0, "z": math.sin(a / 2),
                                                                         "w": math.cos(a / 2)}}})
                if row.get("wp") != last:
                    log(t_ns, 1, f"phase: {core.phase_name(row['wp'])}")
                    last = row.get("wp")
            log(t_end + 1, 2 if r["passed"] else 4, f"{verdict}: score {r['score']:.2f} (fails at 1.0); margins {r['margins']}")
            w.finish()
        paths.append(str(path))
    return paths


def view_cases(environment, task, adverse, theta=None, include_nominal=True, speed=1.0,
               model_path=sp.DEFAULT_MODEL, robot_base=None) -> None:
    """Play every case in MuJoCo's 3D viewer on this laptop, one after another, until the window is closed."""
    import itertools

    import mujoco.viewer

    env, cases = load_environment(environment, robot_base), _load_list(adverse)
    task = resolve_task(task, env)
    scene, task_r, warnings, tf = to_robot_frame(env, task)
    if include_nominal and not any(c.get("id") == "nominal" for c in cases):
        cases = [{"id": "nominal"}] + cases
    model = core.build_model(scene, model_path)
    data = mujoco.MjData(model)
    kin = core.make_kin(model, model_path)
    print(f"{len(cases)} cases at {speed}x speed. Close the window to stop.")
    with mujoco.viewer.launch_passive(model, data) as v:
        v.cam.lookat[:] = [0.15, 0.05, 0.05]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.8, 135.0, -35.0
        for c in itertools.cycle(cases):
            if not v.is_running():
                break
            w = case_to_world(scene, c, tf)
            obs = core.apply_world(model, data, scene, w)
            wps = core.plan(kin, scene, task_r, obs, theta)
            t0 = time.perf_counter()

            def tick():
                lag = data.time - (time.perf_counter() - t0) * speed
                if lag > 0:
                    time.sleep(lag / speed)
                v.sync()
                return v.is_running()

            meas, _ = core.run_mujoco(model, data, scene, wps, on_step=tick)
            if not v.is_running():
                break
            r = core.evaluate(scene, task_r, meas)
            bad = [k for k, ok in r["checks"].items() if not ok]
            print(f"  {'PASS' if r['passed'] else 'FAIL'}  {c.get('id', '?'):<26} score {r['score']:.2f}"
                  + (f"  failed: {', '.join(bad)}" if bad else ""))
            t1 = time.perf_counter()
            while v.is_running() and time.perf_counter() - t1 < 1.0:
                v.sync()
                time.sleep(1 / 60)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("environment")
    p.add_argument("task", help='task JSON, or "auto" to use the target/goal tagged in the USD')
    p.add_argument("adverse")
    p.add_argument("--backend", choices=["antioch", "mujoco"], default="antioch")
    p.add_argument("--watch", action="store_true", help="stream to Mission Control (renders every case; slower)")
    p.add_argument("--label")
    p.add_argument("--session")
    p.add_argument("--repo")
    p.add_argument("--theta", help="learned camera corrections (JSON dict file)")
    p.add_argument("--no-nominal", action="store_true", help="don't add the unperturbed case")
    p.add_argument("--view", action="store_true", help="watch every case in a local MuJoCo 3D window instead")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed for --view")
    p.add_argument("--robot-base", help="x,y,yaw_deg of the robot base, if a USD environment doesn't contain it")
    a = p.parse_args()
    rb = [float(v) for v in a.robot_base.split(",")] if a.robot_base else None
    if a.view:
        view_cases(a.environment, a.task, a.adverse, theta=core.load(a.theta) if a.theta else None,
                   include_nominal=not a.no_nominal, speed=a.speed, robot_base=rb)
        return
    run_adverse_scenarios(a.environment, a.task, a.adverse, label=a.label, backend=a.backend,
                          include_nominal=not a.no_nominal, theta=core.load(a.theta) if a.theta else None,
                          repo=a.repo, watch=a.watch, session=a.session, robot_base=rb)


if __name__ == "__main__":
    main()

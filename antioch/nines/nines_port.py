# /// script
# requires-python = ">=3.10"
# dependencies = ["mujoco>=3.2", "numpy", "matplotlib"]
# ///
"""
Nines Hunter, local side: plan trials with the MuJoCo practice code, run them in Isaac on Antioch,
and compare. Keep this file next to so101_pick.py, mujoco_menagerie/ and alloy-hackathon/.

  0. Copy sim/nines.py into alloy-hackathon/sim/ (once).
  1. Do the two models agree?
       uv run nines_port.py kin-configs
       (cd alloy-hackathon; uv run antioch scenario run so101_kin_check --no-stream)   -> note RUN_ID
       (cd alloy-hackathon; uv run antioch scenario download RUN_ID)
       uv run nines_port.py kin-compare alloy-hackathon/outputs/<...>/kin_check.json
  2. Run a batch in Isaac and compare with MuJoCo's prediction for the same worlds:
       uv run nines_port.py make-batch --policy tuned --params runs/learn/best.json --n 40
       uv run nines_port.py cloud                      # runs bar_batch, downloads, then ingest
     or by hand:
       (cd alloy-hackathon; uv run antioch scenario run bar_batch --no-stream)
       (cd alloy-hackathon; uv run antioch scenario download RUN_ID)
       uv run nines_port.py ingest alloy-hackathon/outputs/<...>/trials.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

try:
    from . import so101_pick as sp
except ImportError:
    import so101_pick as sp

REPO = "." if Path("sim").is_dir() else "alloy-hackathon"
BATCH = "sim/batches/batch.json"   # relative to the repo: under sim/ so Antioch uploads it with the code
KIN = "sim/batches/kin.json"
# MuJoCo body -> words that identify the same link in the Isaac asset
LINK_WORDS = {"shoulder": ["shoulder"], "upper_arm": ["upper"], "lower_arm": ["lower"],
              "wrist": ["wrist"], "gripper": ["gripper"], "moving_jaw_so101_v1": ["jaw"]}


def model_and_kin(path):
    m = sp.build_model(path)
    return m, mujoco.MjData(m), sp.Kinematics(m)


def gripper_range(m):
    return [float(v) for v in m.jnt_range[m.joint("gripper").id]]


# ---------------------------------------------------------------- 1. kinematics agreement
def cmd_kin_configs(args) -> None:
    m, d, kin = model_and_kin(args.model)
    rng = np.random.default_rng(args.seed)
    configs = [list(sp.TAUGHT_ABOVE) + [sp.GRIP_OPEN], list(sp.TAUGHT_GRASP) + [sp.GRIP_OPEN],
               list(kin.place_down) + [sp.GRIP_CLOSED]]
    while len(configs) < args.n:  # random poses near the working area, kept off the floor
        q = sp.TAUGHT_ABOVE + rng.uniform([-1.2, -0.6, -0.6, -0.6, -1.5], [1.2, 0.4, 0.6, 0.3, 1.2])
        q = np.clip(q, m.jnt_range[:5, 0], m.jnt_range[:5, 1])
        if kin.grasp_point(q)[2] > 0.05:
            configs.append(list(q) + [float(rng.uniform(-0.1, 1.5))])
    out = Path(args.repo) / KIN
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"format": "nines-kin-configs-v1", "gripper_range_mujoco": gripper_range(m),
                               "configs": [[round(float(v), 5) for v in c] for c in configs]}, indent=1))
    print(f"Wrote {out} ({len(configs)} poses). Next, in {args.repo}:\n"
          f"  uv run antioch scenario run so101_kin_check --no-stream\n  uv run antioch scenario download RUN_ID")


def kabsch(A, B):
    """Best rotation R and translation t with R @ A + t ~= B (rows are points)."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def cmd_kin_compare(args) -> None:
    rep = json.loads(Path(args.file).read_text())
    m, d, _ = model_and_kin(args.model)
    lo, hi = gripper_range(m)
    names = rep["link_names"]
    print(f"Isaac links: {names}")
    print(f"Isaac gripper limits: [{rep['lower'][5]:.3f}, {rep['upper'][5]:.3f}] rad   MuJoCo: [{lo:.3f}, {hi:.3f}]")
    approx = [c for c in rep["collisions"] if any(w in c["path"].lower() for w in ("jaw", "gripper"))]
    print("Gripper colliders: " + "; ".join(f"{c['path'].split('/')[-1]} ({c['type']}, {c['approximation']})"
                                             for c in approx[:8]))
    pairs = []
    for body, words in LINK_WORDS.items():
        hits = [i for i, n in enumerate(names) if any(w in n.lower() for w in words)]
        if body == "gripper":
            hits = [i for i in hits if "jaw" not in names[i].lower()]
        if len(hits) == 1:
            pairs.append((body, hits[0]))
    print("Matched links: " + ", ".join(f"{b}<->{names[i]}" for b, i in pairs))
    for reader in ("rigidprim", "usd"):
        A, B, per = [], [], []
        for s in rep["samples"]:
            poses = s["poses"].get(reader)
            if not isinstance(poses, list):
                break
            q = np.asarray(s["measured"], dtype=float)
            q_mj = q.copy()
            q_mj[5] = lo + (q[5] - rep["lower"][5]) / (rep["upper"][5] - rep["lower"][5]) * (hi - lo)
            d.qpos[:6] = q_mj
            mujoco.mj_kinematics(m, d)
            for body, i in pairs:
                A.append(d.xpos[m.body(body).id].copy())
                B.append(poses[i])
                per.append(body)
        if not A:
            print(f"[{reader}] no data")
            continue
        A, B = np.asarray(A), np.asarray(B)
        raw = np.linalg.norm(A - B, axis=1)
        R, t = kabsch(A, B)
        fit = np.linalg.norm(A @ R.T + t - B, axis=1)
        yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        print(f"\n[{reader}] same frame, no fitting: median {np.median(raw) * 1000:.1f} mm, worst {raw.max() * 1000:.1f} mm")
        print(f"[{reader}] after best rigid fit (yaw {yaw:+.1f} deg, shift {np.round(t * 1000, 1)} mm): "
              f"median {np.median(fit) * 1000:.1f} mm, worst {fit.max() * 1000:.1f} mm")
        for body in dict.fromkeys(per):
            e = fit[[k for k, b in enumerate(per) if b == body]]
            print(f"    {body:<22} {np.median(e) * 1000:6.1f} mm median")
        if np.median(fit) < 0.01 and args.write_frame:
            Path(args.write_frame).write_text(json.dumps({"R": R.round(6).tolist(), "t": t.round(6).tolist()}))
            print(f"    wrote {args.write_frame} (pass it to make-batch --frame if 'no fitting' was much worse)")
    print("\nRead it like this: a few mm after the fit means the joint conventions agree. If only the fit is "
          "small, the base frames differ: use --frame. If both are large, a joint sign or zero differs: "
          "look at which link goes wrong first.")


# ---------------------------------------------------------------- 2. batches
def cmd_make_batch(args) -> None:
    m, d, kin = model_and_kin(args.model)
    policy = sp.make_policy(args.policy, kin, args.params)
    trials, mj_pass = [], 0
    for i in range(args.n):
        seed = args.seed + i
        w = sp.sample_world(seed)
        w["length_m"], w["thick_m"] = args.length, args.thick  # one bar size per Isaac batch
        w = sp.apply_world(m, d, w)
        cam_xyz, cam_yaw = w["_camera"]
        obs = {"bar_pos": cam_xyz.copy(), "bar_yaw_deg": float(cam_yaw), "q": d.qpos[:6].copy()}
        plan = policy.plan(obs)
        sp.rollout(m, d, policy, w)  # MuJoCo's prediction for exactly this world and plan
        s = sp.evaluate(m, d, w, kin)
        mj_pass += s["passed"]
        trials.append({
            "id": i, "seed": seed, "weight": 1.0,
            "world": {k: round(float(w[k]), 6) for k in
                      ("bar_x", "bar_y", "bar_yaw_deg", "length_m", "thick_m", "mass_kg", "friction")},
            "start_q": [round(float(v), 5) for v in [*sp.TAUGHT_ABOVE, sp.GRIP_OPEN]],
            "waypoints": [{"q": [round(float(v), 5) for v in q], "grip": float(g), "seconds": float(sec)}
                          for q, g, sec in plan],
            "mujoco": {"passed": s["passed"], "checks": s["checks"], "place_error_mm": s["place_error_mm"]},
        })
    batch = {"format": "nines-batch-v1", "policy": args.policy, "params": args.params,
             "gripper_range_mujoco": gripper_range(m), "lift_check_z": sp.LIFT_CHECK_Z,
             "goal": {"xy": sp.GOAL_XY.tolist(), "yaw_deg": sp.GOAL_YAW_DEG,
                      "tol_m": sp.PLACE_TOL_M, "tol_deg": sp.PLACE_TOL_DEG},
             "trials": trials}
    if args.frame:
        batch["frame"] = json.loads(Path(args.frame).read_text())
    out = Path(args.repo) / BATCH
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(batch, indent=1))
    print(f"Wrote {out}: {args.n} trials, policy={args.policy}. MuJoCo predicts {mj_pass}/{args.n} pass.")


def find_trials(path: Path) -> Path:
    if path.is_file():
        return path
    hits = sorted(path.rglob("trials.jsonl"), key=lambda p: p.stat().st_mtime)
    if not hits:
        raise SystemExit(f"No trials.jsonl under {path}")
    return hits[-1]


def cmd_ingest(args) -> None:
    batch = json.loads((Path(args.repo) / BATCH).read_text() if not args.batch else Path(args.batch).read_text())
    by_id = {t["id"]: t for t in batch["trials"]}
    path = find_trials(Path(args.results))
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    n = len(rows)
    w = np.array([by_id[r["id"]].get("weight", 1.0) for r in rows])
    isaac = np.array([r["passed"] for r in rows], dtype=float)
    mj = np.array([by_id[r["id"]]["mujoco"]["passed"] for r in rows], dtype=float)

    def est(x):
        """Self-normalised importance-sampling estimate; with all weights 1 it's the plain success rate."""
        p = float(np.sum(w * x) / np.sum(w))
        se = math.sqrt(max(float(np.sum(w ** 2 * (x - p) ** 2)), 1e-12)) / float(np.sum(w))
        return p, se

    (pi, si), (pm, sm) = est(isaac), est(mj)
    print(f"\n=== {path}  ({n} trials, policy={batch['policy']}) ===")
    print(f"Isaac (Antioch):   {pi:.1%} +/- {si:.1%}")
    print(f"MuJoCo predicted:  {pm:.1%} +/- {sm:.1%}   (same worlds, same plans)")
    both = int(np.sum((isaac == 1) & (mj == 1)))
    neither = int(np.sum((isaac == 0) & (mj == 0)))
    only_mj = [r["seed"] for r in rows if r["passed"] is False and by_id[r["id"]]["mujoco"]["passed"]]
    only_isaac = [r["seed"] for r in rows if r["passed"] is True and not by_id[r["id"]]["mujoco"]["passed"]]
    print(f"Agreement: {both + neither}/{n} trials ({both} both pass, {neither} both fail)")
    if only_mj:
        print(f"  pass in MuJoCo, FAIL in Isaac: seeds {only_mj[:10]}{' ...' if len(only_mj) > 10 else ''}")
    if only_isaac:
        print(f"  FAIL in MuJoCo, pass in Isaac: seeds {only_isaac[:10]}{' ...' if len(only_isaac) > 10 else ''}")
    for c in ("lifted", "placed", "aligned"):
        print(f"  Isaac failed '{c}': {sum(not r['checks'][c] for r in rows)}")
    pe = [r["place_error_mm"] for r in rows if r["checks"]["lifted"]]
    if pe:
        print(f"  Isaac place error (lifted trials): median {np.median(pe):.0f} mm")
    print("Watch a disagreement in MuJoCo: uv run so101_pick.py view --seed SEED --policy ...  "
          "(note: Isaac batches use a fixed bar size)")


def find_run_id(obj):
    """Dig the scenario run id out of `antioch scenario run --json` output, whatever its exact shape."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and k in ("id", "run_id", "scenario_run_id") and len(v) > 8:
                return v
        for v in obj.values():
            hit = find_run_id(v)
            if hit:
                return hit
    if isinstance(obj, list):
        for v in obj:
            hit = find_run_id(v)
            if hit:
                return hit
    return None


def cmd_cloud(args) -> None:
    repo = Path(args.repo)
    cmd = ["uv", "run", "antioch", "scenario", "run", "bar_batch", "--no-stream", "--json",
           "--set", f"batch={BATCH}", "--set", f"frames={args.frames}"]
    if args.session:
        cmd += ["--session", args.session]
    print("Running in Antioch (this waits until the batch finishes):\n  " + " ".join(cmd))
    res = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
    text = res.stdout.strip()
    run_id = None
    for chunk in [text] + text.splitlines():
        try:
            run_id = find_run_id(json.loads(chunk))
        except json.JSONDecodeError:
            continue
        if run_id:
            break
    if not run_id:
        run_id = (re.findall(r"\b[a-z]{2,6}_[A-Za-z0-9]{10,}\b", text + res.stderr) or [None])[-1]
    print(text[-2000:])
    if res.returncode != 0 or not run_id:
        print(res.stderr[-2000:], file=sys.stderr)
        raise SystemExit("Couldn't get a run id. Download by hand: uv run antioch scenario download RUN_ID")
    out = repo / "outputs" / "nines" / run_id
    subprocess.run(["uv", "run", "antioch", "scenario", "download", run_id, "--output", str(out.relative_to(repo))],
                   cwd=repo, check=True)
    args.results = str(out)
    args.batch = None
    cmd_ingest(args)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default=REPO, help="path to the alloy-hackathon checkout")
    p.add_argument("--model", default=sp.DEFAULT_MODEL)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("kin-configs", help="write test poses for so101_kin_check")
    a.add_argument("--n", type=int, default=12)
    a.add_argument("--seed", type=int, default=0)
    a.set_defaults(func=cmd_kin_configs)
    a = sub.add_parser("kin-compare", help="compare so101_kin_check's link positions with MuJoCo")
    a.add_argument("file", help="downloaded kin_check.json")
    a.add_argument("--write-frame", default="frame.json")
    a.set_defaults(func=cmd_kin_compare)
    a = sub.add_parser("make-batch", help="plan trials with MuJoCo and write the batch for bar_batch")
    a.add_argument("--policy", choices=sp.POLICIES, default="tuned")
    a.add_argument("--params", help="best.json from so101_pick.py learn (for --policy tuned)")
    a.add_argument("--n", type=int, default=40)
    a.add_argument("--seed", type=int, default=3000)
    a.add_argument("--length", type=float, default=0.115)
    a.add_argument("--thick", type=float, default=0.016)
    a.add_argument("--frame", help="frame.json from kin-compare, if the base frames differ")
    a.set_defaults(func=cmd_make_batch)
    a = sub.add_parser("ingest", help="compare downloaded Isaac results with MuJoCo's prediction")
    a.add_argument("results", help="downloaded trials.jsonl, or a folder containing it")
    a.add_argument("--batch", help="batch file (default: the repo's current batch)")
    a.set_defaults(func=cmd_ingest)
    a = sub.add_parser("cloud", help="run bar_batch on Antioch, download and ingest in one go")
    a.add_argument("--frames", type=int, default=3, help="save review images for this many trials")
    a.add_argument("--session", help="reuse this Antioch session")
    a.set_defaults(func=cmd_cloud)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

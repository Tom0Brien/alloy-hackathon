"""Web wrapper for the whole pipeline: video -> USD scene -> edit -> robot + task -> adverse variations -> Antioch.

    uv run python webapp/server.py          # then open http://127.0.0.1:8770

Reuses, without changing them:
  capture/overlay_server.py   Nick's video -> OpenAI reconstruction (/generate) and geometry checks (/check)
  capture/usd_export.js       the shared USD writer (scene contract in docs/scene-interface.md)
  pipeline/                   Tom's ingest, build, push and Antioch evaluation (clear_desk / clear_desk_mobile)
  adaptive/                   Junpeng's adverse-variation designer (OpenAI if OPENAI_API_KEY is set, else offline)

New here: the robot and bin are placed visually and written to the capture's sidecar; the initial (control) and a
chosen adverse variation run on Antioch one after the other; results, review-camera videos and every downloaded
artifact (telemetry .rrd, video, trajectories, images) are served back to the browser.
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, unquote, urlparse

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CAPTURE = REPO / "capture"
sys.path.insert(0, str(CAPTURE))

from overlay_server import check_scene, reconstruct
from scene_review import surfaces
from server import ROBOTS, api_key, desk_reference, slug

PORT = int(os.environ.get("WEBAPP_PORT", "8770"))
CAPTURES, RUNS, OUTPUTS, BUILD = REPO / "captures", REPO / "runs", REPO / "outputs", REPO / "build"
SERVABLE = (OUTPUTS, RUNS, CAPTURES, BUILD)
SHARED = {"/video.js": CAPTURE / "video.js", "/usd_export.js": CAPTURE / "usd_export.js",
          "/renderer.js": CAPTURE / "overlay" / "renderer.js"}
ROBOT_INFO = {
    "franka_pedestal": "Franka on a pedestal beside the desk",
    "compact_franka": "Compact mobile base with a Franka on a column",
    "ridgeback_franka": "Clearpath Ridgeback with a Franka",
}
DEFAULT_TASK = "Place the designated target in the goal without contacting protected clutter."
JOBS: dict[str, dict] = {}  # scene name -> {"envs": {env_id: state}, "order": [...], "thread": Thread}
LOCK = threading.Lock()


# ---------------------------------------------------------------- helpers
CHILD_ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
PIPELINE = [sys.executable, "-u", "-m", "pipeline"]  # tests swap this for a stand-in
RUN_SCENE = [sys.executable, "-u", str(HERE / "run_scene.py")]
PILOT = [sys.executable, "-u", "-m", "adaptive.examples.antioch_pilot"]  # Junpeng's exact-USD runner  # evaluates a scenario's captured-geometry USD


def run_py(args: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], cwd=REPO, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout, check=False, env=CHILD_ENV)


def rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(REPO)).replace("\\", "/")


def example_scene() -> dict:
    """A bundled scene in the editor's format, for trying the app without a video or an OpenAI key."""
    scene = json.loads((REPO / "tests" / "fixtures" / "capture_result.json").read_text(encoding="utf-8"))
    scene = {k: scene[k] for k in ("desk_width_cm", "desk_depth_cm", "desktop_shape", "attachments", "objects")}
    desk = dict(name="Desktop", shape=scene["desktop_shape"], width=scene["desk_width_cm"],
                depth=scene["desk_depth_cm"], height=3)
    meshes = [surfaces(dict(p, x=0, y=0, z=0, yaw=0, tilt=0)) for p in [desk, *scene["objects"]]]
    return dict(scene=scene, meshes=meshes, **check_scene(scene))


def extremeness(row: dict, recipes: list[dict]) -> float:
    """How far a variation pushes its factor, as a fraction of the factor's range (0 = control)."""
    if not row.get("factor") or row.get("parameter") is None:
        return 0.0
    rng = next((r.get("range") for r in recipes if r.get("factor") == row["factor"]), None)
    try:
        value = float(row["parameter"])
    except (TypeError, ValueError):
        return 0.5
    if rng and len(rng) == 2:
        span = max(abs(float(rng[0])), abs(float(rng[1]))) or 1.0
        return min(1.0, abs(value) / span)
    return 0.5


BUILD_CHECK = """
import json, sys
from pipeline.build_scene import build_stage
from pipeline.spec import load_spec
out = {}
for path in sys.argv[1:]:
    try:
        stage = build_stage(load_spec(path))
        stage.GetRootLayer().ExportToString()
        out[path] = None
    except Exception as error:
        out[path] = f"{type(error).__name__}: {error}"[-800:]
print(json.dumps(out))
"""


def check_builds(specs: list[str]) -> dict[str, str | None]:
    """For each spec (repo-relative path): None if it loads and its scene USD builds, as `pipeline all` does
    before uploading, else why not. Runs in a child process: a USD crash must not take the web app down."""
    if not specs:
        return {}
    done = run_py(["-c", BUILD_CHECK, *specs], timeout=300)
    try:
        return json.loads(done.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        reason = "scene build crashed: " + (done.stderr.strip()[-600:] or f"exit code {done.returncode}")
        return {spec: reason for spec in specs}


# ---------------------------------------------------------------- prepare: save, validate, design adverse variations
def prepare(body: dict) -> dict:
    name = slug(body.get("name", ""))
    robot = body.get("robot", "franka_pedestal")
    if robot not in ROBOTS:
        raise ValueError(f"Robot must be one of {ROBOTS}.")
    usda, sidecar = body.get("usda"), body.get("sidecar")
    if not isinstance(usda, str) or not usda.startswith("#usda 1.0") or len(usda) > 5_000_000:
        raise ValueError("Expected the exported USD text.")
    if not isinstance(sidecar, dict):
        raise ValueError("Expected the task sidecar.")
    if not any(role == "target" for role in sidecar.get("roles", {}).values()) and not sidecar.get("targets"):
        raise ValueError("Pick at least one object for the robot to move.")
    folder = CAPTURES / name
    folder.mkdir(parents=True, exist_ok=True)
    scene_path, side_path = folder / "scene.usda", folder / "scene.ingest.json"
    scene_path.write_text(usda, encoding="utf-8")
    sidecar = dict(sidecar, name=name, robot=dict(sidecar.get("robot", {}), type=robot))
    side_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")

    ingest = run_py(["-m", "pipeline", "ingest", rel(scene_path), "--robot", robot], timeout=180)
    out = {"name": name, "scene": rel(scene_path), "sidecar": rel(side_path), "ingest_ok": ingest.returncode == 0,
           "ingest_log": (ingest.stdout + ingest.stderr).strip()[-6000:]}
    if ingest.returncode != 0:
        return out
    report = BUILD / f"{name}.ingest.json"
    if report.exists():
        out["ingest_report"] = rel(report)

    setup = {"name": name, "scene": rel(scene_path), "sidecar": rel(side_path), "robot": robot,
             "task": str(body.get("task") or DEFAULT_TASK), "count": max(2, min(12, int(body.get("count", 6)))),
             "seed": int(body.get("seed", 1)), "designer": body.get("designer", "openai")}
    out.update(design(setup))
    return out


def policy_version() -> str:
    """The checkout's commit: the fixed controller the batch is bound to (antioch_pilot checks it again)."""
    done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=False)
    return done.stdout.strip()


def design(setup: dict, previous: Path | None = None, feedback: list[Path] | None = None) -> dict:
    """Run the frozen adaptive designer (Junpeng's algorithm) and describe its batch for the page."""
    batch_dir = RUNS / f"{setup['name']}-{time.strftime('%Y%m%d-%H%M%S')}"
    args = ["-m", "adaptive", setup["scene"], rel(batch_dir), "--team-spec", "pipeline/spec.py",
            "--sidecar", setup["sidecar"], "--robot", setup["robot"], "--task", setup["task"],
            "--policy-version", policy_version(), "--count", str(setup["count"]), "--seed", str(setup["seed"])]
    if previous is not None:
        args += ["--previous", rel(previous), "--feedback", *[rel(f) for f in feedback or []]]
    if setup.get("designer") == "offline" or not api_key():
        args.append("--offline")
    done = run_py(args, timeout=900)
    out = {"designer_log": (done.stdout + done.stderr).strip()[-4000:]}
    batch_file = batch_dir / "batch.json"
    if done.returncode != 0 or not batch_file.exists():
        out["designer_ok"] = False
        return out
    (batch_dir / "webapp-prepare.json").write_text(json.dumps(setup, indent=2), encoding="utf-8")
    batch = json.loads(batch_file.read_text(encoding="utf-8"))
    recipes = batch.get("recipes", [])
    envs = []
    for row in batch["environments"]:
        spec = batch_dir / f"{row['environment_id']}.json"
        envs.append({"id": row["environment_id"], "factor": row.get("factor"), "parameter": row.get("parameter"),
                     "changes": row.get("changes", []), "spec": rel(spec) if spec.exists() else None,
                     "relocated": row.get("relocated_clutter", []),
                     "extremeness": round(extremeness(row, recipes), 3), "control": not row.get("changes")})
    built = check_builds([e["spec"] for e in envs if e["spec"]])  # fail here, not after an Antioch upload
    for env in envs:
        env["build_error"] = built.get(env["spec"]) if env["spec"] else "no spec file"
    ok = [e for e in envs if not e["build_error"]]
    control = next((e for e in ok if e["control"]), None)
    adverse = max((e for e in ok if not e["control"]), key=lambda e: e["extremeness"], default=None)
    out.update(designer_ok=True, name=setup["name"], batch_dir=rel(batch_dir), designer=batch.get("designer", {}),
               recipes=recipes, environments=envs, round=1 + bool(previous),
               reasoning={k: batch.get(k) for k in ("experiment", "experimental_findings", "hypothesis_ledger",
                                                    "findings", "previous_condition_report", "feedback")},
               suggested={"initial": control and control["id"], "adverse": adverse and adverse["id"]})
    return out


def next_round(name: str) -> dict:
    """Feed the latest test's Antioch results back into the designer for the next batch (same scene and task)."""
    job = _load(slug(name))
    if not job:
        raise ValueError("No runs recorded for this scene yet.")
    batch_dir = REPO / job["batch_dir"]
    setup_file = batch_dir / "webapp-prepare.json"
    if not setup_file.exists():
        raise ValueError("This test was made before feedback was supported. Make new versions and test them first.")
    setup = json.loads(setup_file.read_text(encoding="utf-8"))
    ids = {r["environment_id"] for r in json.loads((batch_dir / "batch.json").read_text(encoding="utf-8"))["environments"]}
    feedback = [f for f in sorted((batch_dir / "results").glob("*.json")) if f.stem in ids]
    if not feedback:
        raise ValueError("No Antioch results from this batch yet. Run at least one test first.")
    setup["seed"] = int(setup.get("seed", 1)) + 1
    out = design(setup, batch_dir / "batch.json", feedback)
    out.update(ingest_ok=True, ingest_log=f"Round based on {len(feedback)} Antioch result(s) from {job['batch_dir']}",
               scene=setup["scene"])
    return out


# ---------------------------------------------------------------- run on Antioch (one environment at a time)
def _save(job: dict) -> None:
    keep = {k: v for k, v in job.items() if k != "thread"}
    (REPO / job["batch_dir"] / "webapp-job.json").write_text(json.dumps(keep, indent=2), encoding="utf-8")


def start_runs(body: dict) -> dict:
    name = slug(body.get("name", ""))
    batch_dir = (REPO / str(body.get("batch_dir", ""))).resolve()
    if RUNS.resolve() not in batch_dir.parents or not (batch_dir / "batch.json").exists():
        raise ValueError("Prepare the scene first.")
    runs = body.get("runs") or []
    if not runs or not all(isinstance(r, dict) and r.get("env") and re.fullmatch(r"[a-z0-9-]{1,40}", str(r.get("label")))
                           for r in runs):
        raise ValueError("Choose the initial and adverse environments.")
    seeds = max(1, min(10, int(body.get("seeds", 1))))
    jitter = max(0.0, min(0.05, float(body.get("jitter", 0.0))))
    drop = body.get("drop_pattern") if body.get("drop_pattern") in ("spread", "center") else None
    with LOCK:
        if any(j["thread"].is_alive() for j in JOBS.values() if j.get("thread")):
            raise ValueError("A run is already in progress; wait for it to finish.")
        envs, order = {}, []
        for r in runs:
            spec = batch_dir / f"{r['env']}.json"
            if not spec.exists():
                raise ValueError(f"No spec for {r['env']}.")
            log = batch_dir / f"{r['label']}-{r['env']}.log"
            envs[r["label"]] = {"label": r["label"], "env": r["env"], "title": str(r.get("title", r["label"]))[:200],
                                "spec": rel(spec), "log": rel(log), "state": "queued", "started": None, "ended": None,
                                "summary": None, "exit_code": None}
            order.append(r["label"])
        job = {"name": name, "batch_dir": rel(batch_dir), "created": time.time(), "envs": envs, "order": order,
               "seeds": seeds, "jitter": jitter, "drop": drop, "alloy": bool(body.get("alloy", alloy_ready()))}
        _save(job)
        job["thread"] = threading.Thread(target=_worker, args=(job,), daemon=True)
        JOBS[name] = job
        job["thread"].start()
    return status(name)


def _worker(job: dict) -> None:
    for label in job["order"]:
        st = job["envs"][label]
        st["state"], st["started"] = "running", time.time()
        _save(job)
        batch_file = REPO / job["batch_dir"] / "batch.json"
        bound = bool(json.loads(batch_file.read_text(encoding="utf-8")).get("policy_version"))
        usd = (REPO / st["spec"]).with_suffix(".usda")
        # Prefer the designer's USD: it keeps the captured shapes (a laptop stays a laptop). `pipeline all`
        # rebuilds the scene from the spec, where everything but the targets is a box.
        if bound:  # the exact exported USD, its environment ID, asset version, task and controller binding
            args = [*PILOT, job["batch_dir"] + "/batch.json", "--pipeline-root", ".", "--environment-id", st["env"],
                    "--dispatch", "--results-dir", job["batch_dir"] + "/results"]
        else:
            args = ([*RUN_SCENE, rel(usd), st["spec"]] if usd.exists() else [*PIPELINE, "all", st["spec"]]) + ["--seeds", str(job["seeds"])]
        if job["jitter"] and label != "initial" and not bound:
            args += ["--jitter", str(job["jitter"])]
        if job["drop"] and not bound:
            args += ["--drop-pattern", job["drop"]]
        log = REPO / st["log"]
        try:
            with log.open("w", encoding="utf-8") as handle:
                handle.write("$ python " + " ".join(args[1:]) + "\n")
                handle.flush()
                env = {**CHILD_ENV, "PIPELINE_ALLOY": "1" if job.get("alloy") else "0"}
                proc = subprocess.run(args, cwd=REPO, stdout=handle, stderr=subprocess.STDOUT, check=False, env=env)
            st["exit_code"] = proc.returncode
        except OSError as error:
            st["exit_code"] = -1
            with log.open("a", encoding="utf-8") as handle:
                handle.write(f"\nwebapp: could not start the pipeline: {error}\n")
        found = re.findall(r"summary\s+(\S+summary\.json)", log.read_text(encoding="utf-8", errors="replace"))
        st["summary"] = found[-1].replace("\\", "/") if found else None
        st["ended"] = time.time()
        st["state"] = "done" if st["summary"] else "failed"
        _save(job)


def _load(name: str) -> dict | None:
    if name in JOBS:
        return JOBS[name]
    saved = sorted(RUNS.glob(f"{name}-*/webapp-job.json"), key=lambda p: p.stat().st_mtime)
    return json.loads(saved[-1].read_text(encoding="utf-8")) if saved else None


def jobs() -> list[dict]:
    found = []
    for path in sorted(RUNS.glob("*/webapp-job.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        found.append({"name": job["name"], "batch_dir": job["batch_dir"], "created": job["created"],
                      "labels": job["order"], "states": [job["envs"][k]["state"] for k in job["order"]]})
    return found


def _artifacts(run_dir: Path) -> list[dict]:
    files = []
    if run_dir.exists():
        for p in sorted(run_dir.rglob("*")):
            if p.is_file():
                kind = ("telemetry" if p.suffix == ".rrd" else "video" if p.suffix in (".mp4", ".webm") else
                        "frames" if p.name == "video_frames.zip" else "image" if p.suffix in (".png", ".jpg") else
                        "data" if p.suffix in (".json", ".jsonl", ".csv", ".mcap") else
                        "log" if p.suffix in (".log", ".txt") else "file")
                files.append({"name": str(p.relative_to(run_dir)).replace("\\", "/"), "path": rel(p), "kind": kind,
                              "bytes": p.stat().st_size})
    return files


def _ffmpeg() -> str | None:
    import shutil

    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001 - optional
        return None


def _video_for(run_dir: Path, reported: str | None) -> dict | None:
    """An MP4 if there is (or can be made) one, else the JPEG frame archive for the in-browser player."""
    if reported and (REPO / reported).exists():
        return {"mp4": rel(REPO / reported)}
    if not run_dir.exists():
        return None
    mp4 = next(iter(sorted(run_dir.rglob("*.mp4"))), None)
    if mp4:
        return {"mp4": rel(mp4)}
    frames = next(iter(sorted(run_dir.rglob("video_frames.zip"))), None)
    if not frames:
        return None
    ffmpeg = _ffmpeg()
    if ffmpeg:
        import tempfile

        target = frames.with_name("video.mp4")
        try:
            with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(frames) as archive:
                archive.extractall(tmp)
                fps_file = Path(tmp) / "fps.txt"
                fps = fps_file.read_text().strip() if fps_file.exists() else "30"
                subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", fps, "-i",
                                str(Path(tmp) / "frame_%05d.jpg"), "-c:v", "libx264", "-crf", "20", "-pix_fmt",
                                "yuv420p", "-movflags", "+faststart", str(target)], check=True, timeout=300)
            return {"mp4": rel(target), "frames": rel(frames)}
        except (OSError, subprocess.SubprocessError, zipfile.BadZipFile):
            pass
    return {"frames": rel(frames)}


def status(name: str) -> dict:
    name = slug(name)
    job = _load(name)
    if not job:
        raise ValueError("No runs recorded for this scene yet.")
    thread = job.get("thread")
    alloy_thread = ALLOY_JOBS.get(name)
    out = {"name": name, "batch_dir": job["batch_dir"], "running": bool(thread and thread.is_alive()),
           "alloy_running": bool(alloy_thread and alloy_thread.is_alive()), "alloy_ready": alloy_ready(),
           "seeds": job["seeds"], "jitter": job["jitter"], "envs": []}
    for label in job["order"]:
        st = dict(job["envs"][label])
        if st["state"] == "running" and not out["running"]:
            st["state"] = "interrupted"  # the server stopped mid-run
        log = REPO / st["log"]
        st["log_tail"] = log.read_text(encoding="utf-8", errors="replace")[-5000:] if log.exists() else ""
        st["elapsed_s"] = round((st["ended"] or time.time()) - st["started"]) if st["started"] else 0
        invocation = re.search(r"invocation (\S+?)[ ;]", st["log_tail"])
        if st["state"] == "running" and invocation and (OUTPUTS / invocation.group(1) / "summary.json").exists():
            st["phase"] = "alloy"  # the run is back from Antioch; failed runs are being sent to Alloy
        pilot = REPO / job["batch_dir"] / "results" / f"{st['env']}.json"
        if pilot.exists():
            try:
                record = json.loads(pilot.read_text(encoding="utf-8"))
                st["pilot"] = {"status": record.get("status"), "layout": [r.get("layout_check") for r in record.get("runs", [])],
                               "scene_check": (record.get("scene_check") or {}).get("outcome")}
            except (OSError, ValueError):
                pass
        if st["summary"] and (REPO / st["summary"]).exists():
            summary = json.loads((REPO / st["summary"]).read_text(encoding="utf-8"))
            out_dir = (REPO / st["summary"]).parent
            st["invocation_id"] = summary.get("invocation_id")
            st["output_dir"] = rel(out_dir)
            st["runs"] = []
            for r in summary.get("runs", []):
                run_dir = out_dir / r["run_id"]
                results = r.get("results") or {}
                st["runs"].append({k: r.get(k) for k in ("run_id", "outcome", "seed", "drop_pattern", "cans_cleared",
                                                         "cans_total", "failures", "error")} |
                                  {"clutter_contacts": results.get("clutter_contacts"), "alloy": _alloy_for(run_dir),
                                   "video": _video_for(run_dir, r.get("video")), "artifacts": _artifacts(run_dir)})
        out["envs"].append(st)
    return out


ALLOY_JOBS: dict[str, threading.Thread] = {}


def alloy_ready() -> bool:
    """Alloy uploads need ALLOY_API_KEY (environment or the repository .env)."""
    if os.environ.get("ALLOY_API_KEY"):
        return True
    env = REPO / ".env"
    try:
        lines = env.read_text(encoding="utf-8-sig", errors="replace").splitlines() if env.exists() else []
    except OSError:
        return False
    return any(line.split("=", 1)[0].strip() == "ALLOY_API_KEY" and line.split("=", 1)[1].strip() for line in lines if "=" in line)


def _alloy_for(run_dir: Path) -> dict | None:
    """Alloy's diagnosis of a failed run (pipeline/alloy_failures.py), or why there isn't one."""
    agent, upload = run_dir / "alloy-agent.json", run_dir / "alloy-upload.json"
    out = {}
    try:
        if agent.exists():
            reply = json.loads(agent.read_text(encoding="utf-8"))
            out["answer"] = reply.get("answer") or reply.get("message")
        if upload.exists():
            state = json.loads(upload.read_text(encoding="utf-8"))
            out["error"] = state.get("error")
            out["uploaded"] = bool(state.get("key"))
    except (OSError, ValueError):
        return None
    return out or None


def ask_alloy(name: str) -> dict:
    """Re-run the Alloy follow-up (upload + diagnosis) for every failed run of the scene's latest test."""
    name = slug(name)
    job = _load(name)
    if not job:
        raise ValueError("No runs recorded for this scene yet.")
    if ALLOY_JOBS.get(name) and ALLOY_JOBS[name].is_alive():
        return status(name)
    dirs = [(REPO / st["summary"]).parent for st in job["envs"].values() if st.get("summary") and (REPO / st["summary"]).exists()]
    if not dirs:
        raise ValueError("No finished runs to diagnose.")
    log = REPO / job["batch_dir"] / "alloy.log"

    def work():
        with log.open("a", encoding="utf-8") as handle:
            for directory in dirs:
                handle.write(f"$ python -m pipeline alloy-failures {rel(directory)}\n")
                handle.flush()
                subprocess.run([*PIPELINE, "alloy-failures", rel(directory)], cwd=REPO, stdout=handle,
                               stderr=subprocess.STDOUT, check=False, env=CHILD_ENV)

    ALLOY_JOBS[name] = threading.Thread(target=work, daemon=True)
    ALLOY_JOBS[name].start()
    return status(name)


def bundle(name: str) -> tuple[str, bytes]:
    """Everything for one scene's latest run: specs, logs, summaries and every downloaded artifact."""
    import io

    job = _load(slug(name))
    if not job:
        raise ValueError("No runs recorded for this scene yet.")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for label in job["order"]:
            st = job["envs"][label]
            for key in ("spec", "log"):
                if (REPO / st[key]).exists():
                    archive.write(REPO / st[key], f"{label}/{Path(st[key]).name}")
            if st.get("summary") and (REPO / st["summary"]).exists():
                out_dir = (REPO / st["summary"]).parent
                for p in out_dir.rglob("*"):
                    if p.is_file():
                        archive.write(p, f"{label}/antioch/{p.relative_to(out_dir).as_posix()}")
    return f"{slug(name)}-results.zip", buffer.getvalue()


# ---------------------------------------------------------------- HTTP
class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(HERE), **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):  # quieter console: API calls only
        if "/api/" in (args[0] if args else ""):
            super().log_message(fmt, *args)

    def reply(self, code: int, payload) -> None:
        data = json.dumps(payload, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_file(self, path: Path, download: bool = False) -> None:
        """Serve a file with HTTP range support: browsers need it to seek in a video."""
        size = path.stat().st_size
        first, last, code = 0, size - 1, 200
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", (self.headers.get("Range") or "").strip())
        if match and (match.group(1) or match.group(2)) and size:
            if match.group(1):
                first = int(match.group(1))
                last = min(int(match.group(2)), size - 1) if match.group(2) else size - 1
            else:  # the last N bytes
                first = max(0, size - int(match.group(2)))
            if first > last:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            code = 206
        self.send_response(code)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(last - first + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        self.end_headers()
        try:
            with path.open("rb") as handle:
                handle.seek(first)
                left = last - first + 1
                while left > 0:
                    chunk = handle.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # the browser stopped this request (normal while seeking)

    def safe_path(self, value: str) -> Path:
        path = (REPO / unquote(value)).resolve()
        if not any(base.resolve() in path.parents for base in SERVABLE) or not path.is_file() or path.name == ".env":
            raise ValueError("No such file.")
        return path

    def do_GET(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        try:
            if url.path in SHARED:
                return self.send_file(SHARED[url.path])
            if url.path == "/api/config":
                return self.reply(200, {"robots": [{"id": r, "label": ROBOT_INFO.get(r, r)} for r in ROBOTS],
                                        "openai": bool(api_key()), "alloy": alloy_ready(), "task": DEFAULT_TASK})
            if url.path == "/api/status":
                return self.reply(200, status(query.get("name", [""])[0]))
            if url.path == "/api/jobs":
                return self.reply(200, {"jobs": jobs()})
            if url.path == "/api/bundle":
                filename, data = bundle(query.get("name", [""])[0])
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.end_headers()
                self.wfile.write(data)
                return None
            if url.path.startswith("/files/"):
                return self.send_file(self.safe_path(url.path[len("/files/"):]), download="download" in query)
            if url.path == "/api/frames":
                with zipfile.ZipFile(self.safe_path(query["zip"][0])) as archive:
                    names = sorted(n for n in archive.namelist() if n.lower().endswith(".jpg"))
                    fps = float(archive.read("fps.txt").decode().strip()) if "fps.txt" in archive.namelist() else 30.0
                return self.reply(200, {"count": len(names), "fps": fps})
            if url.path == "/api/frame":
                with zipfile.ZipFile(self.safe_path(query["zip"][0])) as archive:
                    names = sorted(n for n in archive.namelist() if n.lower().endswith(".jpg"))
                    data = archive.read(names[max(0, min(len(names) - 1, int(query["i"][0])))])
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return None
        except (ValueError, KeyError, zipfile.BadZipFile) as error:
            return self.reply(400, {"error": str(error)})
        return super().do_GET()

    def do_POST(self):
        host = self.headers.get("Host")
        if host not in {f"localhost:{PORT}", f"127.0.0.1:{PORT}"} or self.headers.get("Origin") != f"http://{host}":
            return self.reply(403, {"error": f"Open the app at http://127.0.0.1:{PORT}"})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 14_000_000:
                return self.reply(413, {"error": "Request too large or empty."})
            body = json.loads(self.rfile.read(size))
            if self.path == "/generate":
                images = body["images"]
                if not isinstance(images, list) or not 1 <= len(images) <= 6 or not all(
                        isinstance(s, str) and re.fullmatch(r"data:image/jpeg;base64,[A-Za-z0-9+/]+=*", s) for s in images):
                    raise ValueError("Provide one to six JPEG frames.")
                key = api_key()
                if not key:
                    return self.reply(503, {"error": "Building a scene from video needs an OpenAI key in the .env file. Try the sample scene meanwhile."})
                result = reconstruct(images, desk_reference(body.get("reference", {})), key)
            elif self.path == "/check":
                result = check_scene(body)
            elif self.path == "/api/example":
                result = example_scene()
            elif self.path == "/api/prepare":
                result = prepare(body)
            elif self.path == "/api/run":
                result = start_runs(body)
            elif self.path == "/api/next":
                result = next_round(body.get("name", ""))
            elif self.path == "/api/alloy":
                result = ask_alloy(body.get("name", ""))
            else:
                return self.reply(404, {"error": "Unknown endpoint."})
            self.reply(200, result)
        except HTTPError as exc:
            self.reply(502, {"error": f"Vision request failed (HTTP {exc.code}). Check the key, model access and quota."})
        except (URLError, TimeoutError):
            self.reply(502, {"error": "Vision request timed out or could not connect."})
        except (TypeError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
            self.reply(400, {"error": str(exc)})


if __name__ == "__main__":
    print(f"Open http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()

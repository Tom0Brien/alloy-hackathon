"""realsim command line. Every stage reads/writes the run directory, so stages can be re-run alone.

  realsim all capture.mp4 --run runs/kitchen                 # the whole pipeline
  realsim frames capture.mp4 --run runs/kitchen              # 1. keyframes
  realsim reconstruct --run runs/kitchen                     # 1. MapAnything -> aligned RGB-D, TSDF
  realsim build --run runs/kitchen                           # 2. scene spec, textures, URDF, MJCF
  realsim autofix --run runs/kitchen                         # 2. deterministic physics fixes
  realsim agent --run runs/kitchen                           # 2. Claude fixes the scene
  realsim validate --run runs/kitchen                        # 2. checks + render comparison
  realsim splat --run runs/kitchen                           # optional: Gaussian splat (CUDA)
  realsim tasks --run runs/kitchen [--tasks tasks.yaml]      # 3. robot tasks + onboard cameras
  realsim enhance --run runs/kitchen --backend gemini        # 4. reference-guided photoreal feed
  realsim synth runs/_synthetic                              # synthetic capture for testing
"""

from __future__ import annotations

import json
from pathlib import Path

import typer

from realsim.project import Run

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)


def _run(path: Path) -> Run:
    return Run.at(path)


def _print(data) -> None:
    typer.echo(json.dumps(data, indent=2, default=str))


@app.command()
def synth(out: Path, frames: int = 180, width: int = 640, height: int = 480, seed: int = 0):
    """Render a synthetic walkaround video of a known tabletop scene (ground truth alongside)."""
    from realsim.synthetic.capture import make_capture

    typer.echo(make_capture(out, n_frames=frames, width=width, height=height, seed=seed))


@app.command()
def frames(video: Path, run: Path = typer.Option(...), max_frames: int = 48, max_side: int = 1024,
           min_change: float = 2.0):
    """Select sharp, well-spread keyframes from the video."""
    from realsim.ingest.frames import select_keyframes

    r = _run(run)
    target = r.input / video.name
    if video.resolve() != target.resolve():
        target.write_bytes(video.read_bytes())
    paths = select_keyframes(target, r, max_frames=max_frames, max_side=max_side, min_change=min_change)
    typer.echo(f"{len(paths)} keyframes -> {r.frames}")


@app.command()
def reconstruct(run: Path = typer.Option(...), backend: str = "photogrammetry", table_height: float = None,
                scale: float = None, capture_dir: Path = None, checkpoint: str = None):
    """Feed-forward reconstruction, gravity/metric alignment, point cloud and TSDF meshes."""
    from realsim.recon.fuse import reconstruct as rec

    kw = {}
    if backend == "oracle":
        if not capture_dir:
            raise typer.BadParameter("--capture-dir is required for the oracle backend")
        kw["capture_dir"] = capture_dir
    if checkpoint:
        kw["checkpoint"] = checkpoint
    r = _run(run)
    rec(r, backend=backend, table_height=table_height, scale=scale, **kw)
    stats = next((json.loads((r.recon / f).read_text()) for f in ("photogrammetry.json", "fusion.json")
                  if (r.recon / f).exists()), {})
    _print({"alignment": json.loads((r.recon / "alignment.json").read_text()), "reconstruction": stats})


@app.command()
def colmap(run: Path = typer.Option(...)):
    """Export the aligned reconstruction as a COLMAP model (for any splat trainer)."""
    from realsim.recon.base import Reconstruction
    from realsim.recon.colmap_export import export_colmap

    r = _run(run)
    typer.echo(export_colmap(Reconstruction.load(r.recon_npz), r.recon / "points.ply", r.recon / "colmap"))


@app.command()
def build(run: Path = typer.Option(...), coacd: bool = True, atlas: int = 2048):
    """Segment, model objects, bake video textures, write scene.json + URDF + MJCF."""
    from realsim.scene.build import build_scene

    spec = build_scene(_run(run), use_coacd=coacd, atlas=atlas)
    _print([{"id": o.id, "role": o.role, "pos": [round(v, 3) for v in o.pos], "notes": o.notes} for o in spec.objects])


@app.command()
def autofix(run: Path = typer.Option(...)):
    """Deterministic fixes: settle-and-snap, mass sanity, speckle removal."""
    from realsim.scene.autofix import autofix as fix

    _print(fix(_run(run)))


@app.command()
def validate(run: Path = typer.Option(...), render: bool = True):
    """Physics, URDF, coverage and render-fidelity checks -> scene/report.json."""
    from realsim.scene.build import write_outputs
    from realsim.scene.spec import SceneSpec
    from realsim.scene.validate import validate as val

    r = _run(run)
    write_outputs(SceneSpec.load(r.scene_json), r)
    rep = val(r, render=render)
    _print({"ok": rep.get("ok"), "issues": rep.get("issues"), "visual": rep.get("visual", {}).get("summary"),
            "silhouette_iou": rep.get("visual", {}).get("objects"), "urdf": rep.get("urdf")})


@app.command()
def agent(run: Path = typer.Option(...), model: str = "claude-opus-5-5", max_turns: int = 60,
          budget_usd: float = 5.0):
    """Claude inspects renders vs the video and fixes the scene until it validates."""
    from realsim.agent.loop import run_agent

    out = run_agent(_run(run), model=model, max_turns=max_turns, budget_usd=budget_usd)
    _print({"finished": out["finished"], "result": out["result"], "issues": out["final"]["issues"]})


@app.command()
def splat(run: Path = typer.Option(...), iters: int = 7000):
    """Train a Gaussian splat in the scene frame (CUDA + gsplat)."""
    from realsim.splat.train import train_splat

    _print(train_splat(_run(run), iters=iters))


@app.command()
def tasks(run: Path = typer.Option(...), tasks_file: Path = typer.Option(None, "--tasks"), res: str = "640x480",
          fps: int = 30, use_splat: bool = typer.Option(False, "--splat"), robot: str = "google_robot"):
    """Run robot tasks (auto-generated if no file) and record the onboard cameras. --robot google_robot|panda"""
    from realsim.robot.tasks import load_tasks, run_tasks

    w, h = (int(v) for v in res.lower().split("x"))
    results = run_tasks(_run(run), load_tasks(tasks_file) if tasks_file else None, resolution=(w, h), fps=fps,
                        splat=use_splat, robot=robot)
    _print([{"task": r["task"]["name"], "success": r["success"], "reasons": r["failure_reasons"],
             "place_error_m": r["place_error_m"]} for r in results])


@app.command()
def enhance(run: Path = typer.Option(...), task: str = "all", backend: str = "gemini", keyframe_every: int = 8,
            model: str = None, max_frames: int = None):
    """Reference-guided photoreal camera feed: reprojected real pixels + an image/video model."""
    from realsim.enhance.pipeline import enhance_task

    r = _run(run)
    names = [p.name for p in sorted((r.root / "tasks").iterdir()) if (p / "cameras.json").exists()] \
        if task == "all" else [task]
    _print({n: enhance_task(r, n, backend, keyframe_every=keyframe_every, model=model, max_frames=max_frames)
            for n in names})


@app.command(name="all")
def run_all(video: Path, run: Path = typer.Option(...), backend: str = "photogrammetry", table_height: float = None,
            use_agent: bool = typer.Option(True, "--agent/--no-agent"), enhance_backend: str = "gemini",
            res: str = "640x480", fps: int = 30, capture_dir: Path = None, robot: str = "google_robot",
            scale: float = None):
    """Video -> scene -> (agent) -> robot tasks -> enhanced onboard video."""
    if backend == "photogrammetry":          # MVS wants many full-resolution views
        frames(video, run=run, max_frames=120, max_side=1920, min_change=1.0)
    else:
        frames(video, run=run, max_frames=48, max_side=1024, min_change=2.0)
    reconstruct(run=run, backend=backend, table_height=table_height, scale=scale, capture_dir=capture_dir,
                checkpoint=None)
    build(run=run, coacd=True, atlas=2048)
    autofix(run=run)
    if use_agent:
        agent(run=run, model="claude-opus-5-5", max_turns=60, budget_usd=5.0)
    validate(run=run, render=True)
    tasks(run=run, tasks_file=None, res=res, fps=fps, use_splat=False, robot=robot)
    enhance(run=run, task="all", backend=enhance_backend, keyframe_every=8, model=None, max_frames=None)


if __name__ == "__main__":
    app()

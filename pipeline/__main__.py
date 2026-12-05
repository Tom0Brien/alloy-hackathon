"""Scene spec → USD → Antioch asset → clear_desk evaluation.

    uv run python -m pipeline build specs/simple_desk.json
    uv run python -m pipeline push  specs/simple_desk.json
    uv run python -m pipeline eval  specs/simple_desk.json --seeds 3 --jitter 0.02
    uv run python -m pipeline all   specs/simple_desk.json --seeds 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pipeline.build_scene import write_scene
from pipeline.spec import load_spec

ASSET_PREFIX = "desk-eval"


def build(spec_path: str) -> tuple[Path, str, str]:
    spec = load_spec(spec_path)
    path, version = write_scene(spec, "build")
    print(f"built   {path}  version {version}")
    return path, f"{ASSET_PREFIX}/{spec.name}", version


def push(spec_path: str) -> tuple[str, str]:
    import antioch

    path, name, version = build(spec_path)
    description = json.loads(Path(spec_path).read_text()).get("description", f"Desk scene from {spec_path}")
    with antioch.Client() as client:
        client.asset.push(path, name=name, version=version, description=description)
    print(f"pushed  {name}@{version}")
    return name, version


def evaluate(
    scenario: str, asset: str, version: str, seeds: int, jitter: float, timeout: str, drop_patterns: list[str]
) -> dict:
    import antioch

    params = {"scene_asset": asset, "scene_version": version, "seed": list(range(1, seeds + 1))}
    if jitter:
        params["xy_jitter_m"] = jitter
    if drop_patterns:
        params["drop_pattern"] = drop_patterns
    count = seeds * max(1, len(drop_patterns))
    with antioch.Client() as client:
        submission = client.scenario.run(scenario, set=params, timeout=timeout, stream=False)
        print(f"eval    {scenario}: invocation {submission.invocation_id} ({count} run(s)); waiting…")
        outcome = submission.wait()
        out_dir = Path("outputs") / submission.invocation_id
        out_dir.mkdir(parents=True, exist_ok=True)
        runs = []
        for run in outcome.runs:
            results = run.results or {}
            runs.append(
                {
                    "run_id": run.scenario_run_id,
                    "outcome": str(run.outcome),
                    "seed": results.get("seed"),
                    "drop_pattern": results.get("drop_pattern"),
                    "cans_cleared": results.get("cans_cleared"),
                    "cans_total": results.get("cans_total"),
                    "failures": [c.get("failure_reason") for c in results.get("cans", [])],
                    "error": results.get("error"),
                    "results": results,
                }
            )
        try:
            client.scenario.download(invocation_id=submission.invocation_id, output=out_dir)
        except Exception as error:  # noqa: BLE001 - the summary is still useful without artifacts
            print(f"warning: artifact download failed: {error}", file=sys.stderr)
    for r in runs:
        r["video"] = ensure_video(out_dir / r["run_id"])
    summary = {"scene_asset": asset, "scene_version": version, "invocation_id": submission.invocation_id, "runs": runs}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print_table(runs)
    print(f"summary {out_dir / 'summary.json'}")
    return summary


def ensure_video(run_dir: Path) -> str | None:
    """Return the run's MP4, encoding it from ``video_frames.zip`` with local ffmpeg when needed."""
    import shutil
    import subprocess
    import tempfile
    import zipfile

    video = run_dir / "video.mp4"
    frames = run_dir / "video_frames.zip"
    if video.exists():
        return str(video)
    if not frames.exists():
        return None
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print(f"warning: install ffmpeg to turn {frames} into an MP4", file=sys.stderr)
        return None
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(frames) as archive:
        archive.extractall(tmp)
        fps = (Path(tmp) / "fps.txt").read_text().strip()
        subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-framerate", fps, "-i", str(Path(tmp) / "frame_%05d.jpg"),
             "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)],
            check=True,
        )
    return str(video)


def print_table(runs: list[dict]) -> None:
    print(f"\n{'seed':>4}  {'drop':<7} {'outcome':<10} {'cleared':>7}  failures{'':<30} run")
    for r in sorted(runs, key=lambda r: (r["drop_pattern"] or "", r["seed"] or 0)):
        cleared = f"{r['cans_cleared']}/{r['cans_total']}" if r["cans_total"] is not None else "-"
        failures = ",".join(f or "-" for f in r["failures"]) or (r["error"] or "-")
        print(f"{r['seed'] or '-':>4}  {r['drop_pattern'] or '-':<7} {r['outcome']:<10} {cleared:>7}  {failures:<38} {r['run_id']}")
        for can in (r["results"] or {}).get("cans", []):
            if can.get("displaced"):
                d = can["displaced"]
                print(f"      can {can['can']} displaced at t={d['t']} s while handling can {d['while_can']} ({d['phase']})")
        if r.get("video"):
            print(f"      video {r['video']}")
    total = sum(r["cans_total"] or 0 for r in runs)
    cleared = sum(r["cans_cleared"] or 0 for r in runs)
    print(f"\ncans cleared: {cleared}/{total} across {len(runs)} run(s)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pipeline", description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["build", "push", "eval", "all"])
    parser.add_argument("spec", help="scene spec JSON, e.g. specs/simple_desk.json")
    parser.add_argument("--seeds", type=int, default=1, help="number of seeded runs (1..N)")
    parser.add_argument("--jitter", type=float, default=0.0, help="uniform XY noise per can, metres")
    parser.add_argument("--timeout", default="15m", help="per-run execution timeout")
    parser.add_argument(
        "--drop-pattern", nargs="+", choices=["spread", "center"], default=[],
        help="release point(s) over the bin; several values run as a comparison grid",
    )
    args = parser.parse_args(argv)

    if args.command == "build":
        build(args.spec)
    elif args.command == "push":
        push(args.spec)
    else:
        if args.command == "all":
            asset, version = push(args.spec)
        else:
            _, asset, version = build(args.spec)
        scenario = load_spec(args.spec).scenario
        summary = evaluate(scenario, asset, version, args.seeds, args.jitter, args.timeout, args.drop_pattern)
        return 0 if all(r["outcome"].endswith("passed") for r in summary["runs"]) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

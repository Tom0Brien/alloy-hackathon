"""Scene spec or reconstructed capture → USD → Antioch asset → scene check → clear_desk evaluation.

    uv run python -m pipeline build  specs/simple_desk.json
    uv run python -m pipeline push   specs/simple_desk.json
    uv run python -m pipeline eval   specs/simple_desk.json --seeds 3 --jitter 0.02
    uv run python -m pipeline all    specs/simple_desk.json --seeds 3
    uv run python -m pipeline check  specs/simple_desk.json
    uv run python -m pipeline ingest captures/workspace_proto/workspace.usda [--sidecar X] [--robot compact_franka]
                                     [--push] [--check] [--eval --seeds 3]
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
    path, name, version = build(spec_path)
    description = json.loads(Path(spec_path).read_text()).get("description", f"Desk scene from {spec_path}")
    return publish(path, name, version, description)


def publish(path: Path, name: str, version: str, description: str) -> tuple[str, str]:
    import antioch

    with antioch.Client() as client:
        client.asset.push(path, name=name, version=version, description=description)
    print(f"pushed  {name}@{version}")
    return name, version


def scene_check(asset: str, version: str, timeout: str) -> bool:
    """Run the scene_check scenario; print each check; True when the scene is sound."""
    import antioch

    with antioch.Client() as client:
        try:
            submission = client.scenario.run(
                "scene_check", set={"scene_asset": asset, "scene_version": version}, timeout=timeout, stream=False
            )
            invocation = submission.invocation_id
            print(f"check   scene_check: invocation {invocation}; waiting…")
            (run,) = submission.wait().runs
        except antioch.errors.Conflict as error:  # see resend_conflict_invocation
            invocation = resend_conflict_invocation(error)
            if invocation is None:
                raise
            print(f"check   SDK resend refused; re-attaching to admitted invocation {invocation} (no new run)")
            (run,) = client.submission(invocation).wait().runs
            if (run.scenario, (run.results or {}).get("scene_asset")) != ("scene_check", asset):
                raise RuntimeError(f"invocation {invocation} is not this scene's scene_check") from error
        out_dir = Path("outputs") / invocation
        try:
            client.scenario.download(invocation_id=invocation, output=out_dir)
        except Exception as error:  # noqa: BLE001
            print(f"warning: artifact download failed: {error}", file=sys.stderr)
    checks = (run.results or {}).get("checks", [])
    for check in checks:
        print(f"  {'ok ' if check['passed'] else 'BAD'}  {check['criterion']}: {check.get('detail', '')}")
    passed = str(run.outcome).endswith("passed")
    print(f"scene   {'sound' if passed else 'PROBLEM (fix the scene before judging the robot)'}  run {run.scenario_run_id}")
    (out_dir / "scene_check.json").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / "scene_check.json").write_text(json.dumps({"outcome": str(run.outcome), "results": run.results}, indent=2, default=str))
    return passed


RESEND_CONFLICT = r"idempotency key '([0-9a-f]+):scenario:\d+' belongs to another scenario submission"


def resend_conflict_invocation(error: Exception) -> str | None:
    """The invocation an SDK resend collided with, if ``error`` is that known Antioch conflict.

    The SDK sometimes resends a submission the platform already admitted; the platform refuses the resend
    ("submission replay changes the member ...") while the admitted run carries on.
    """
    import re

    match = re.search(RESEND_CONFLICT, str(error))
    return match.group(1) if match else None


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
    reattached = None
    with antioch.Client() as client:
        try:
            submission = client.scenario.run(scenario, set=params, timeout=timeout, stream=False)
            invocation = submission.invocation_id
            print(f"eval    {scenario}: invocation {invocation} ({count} run(s)); waiting…")
            outcome = submission.wait()
        except antioch.errors.Conflict as error:
            invocation = resend_conflict_invocation(error)
            if invocation is None:
                raise
            print(f"eval    SDK resend refused; re-attaching to admitted invocation {invocation} (no new run)")
            outcome = client.submission(invocation).wait()
            for run in outcome.runs:
                results = run.results or {}
                if (run.scenario, results.get("scene_asset"), results.get("scene_version")) != (scenario, asset, version):
                    raise RuntimeError(f"invocation {invocation} is not this scene's {scenario} run") from error
            reattached = {"reason": "SDK resend of the admitted submission was refused (Conflict)",
                          "invocation_id": invocation}
        out_dir = Path("outputs") / invocation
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
            client.scenario.download(invocation_id=invocation, output=out_dir)
        except Exception as error:  # noqa: BLE001 - the summary is still useful without artifacts
            print(f"warning: artifact download failed: {error}", file=sys.stderr)
    for r in runs:
        r["video"] = ensure_video(out_dir / r["run_id"])
    summary = {"scene_asset": asset, "scene_version": version, "invocation_id": invocation, "runs": runs}
    if reattached:
        summary["reattached"] = reattached
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    import os

    if os.environ.get("PIPELINE_ALLOY", "1") != "0":  # the web app can switch the Alloy follow-up off
        try:
            from pipeline.alloy_failures import process_failures

            process_failures(out_dir, summary)
        except Exception as error:  # noqa: BLE001 - the evaluation result stands without Alloy
            print(f"warning: Alloy follow-up skipped: {error}", file=sys.stderr)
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
        for key, contact in ((r["results"] or {}).get("clutter_contacts") or {}).items():
            print(f"      clutter contact (proxy) {key} at t={contact['t']} s, can {contact['while_can']} ({contact['phase']})")
        for can in (r["results"] or {}).get("cans", []):
            if can.get("displaced"):
                d = can["displaced"]
                print(f"      can {can['can']} displaced at t={d['t']} s while handling can {d['while_can']} ({d['phase']})")
        if r.get("video"):
            print(f"      video {r['video']}")
    total = sum(r["cans_total"] or 0 for r in runs)
    cleared = sum(r["cans_cleared"] or 0 for r in runs)
    print(f"\ncans cleared: {cleared}/{total} across {len(runs)} run(s)")


def _add_eval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seeds", type=int, default=1, help="number of seeded runs (1..N)")
    parser.add_argument("--jitter", type=float, default=0.0, help="uniform XY noise per can, metres")
    parser.add_argument("--timeout", default="15m", help="per-run execution timeout")
    parser.add_argument(
        "--drop-pattern", nargs="+", choices=["spread", "center"], default=[],
        help="release point(s) over the bin; several values run as a comparison grid",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pipeline", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "push", "eval", "all", "check"):
        sub = commands.add_parser(name)
        sub.add_argument("spec", help="scene spec JSON, e.g. specs/simple_desk.json")
        _add_eval_args(sub)
    ingest = commands.add_parser("ingest", help="turn a reconstruction capture USD into an evaluation scene")
    ingest.add_argument("capture", help="the reconstruction pipeline's .usda/.usdz")
    ingest.add_argument("--sidecar", help="<capture>.ingest.json by default, if present")
    ingest.add_argument("--robot", help="franka_pedestal | compact_franka | ridgeback_franka (default: sidecar, else pedestal)")
    ingest.add_argument("--targets", help="comma-separated object classes to clear (default: the sidecar's, else can)")
    ingest.add_argument("--push", action="store_true", help="publish the scene to Antioch")
    ingest.add_argument("--check", action="store_true", help="publish, then run scene_check (implies --push)")
    ingest.add_argument("--eval", action="store_true", help="publish, check, then evaluate the robot (implies --check)")
    _add_eval_args(ingest)
    alloy = commands.add_parser("alloy", help="export downloaded runs as Alloy missions (.mcap + metadata.json)")
    alloy.add_argument("invocation", help="outputs/<invocation_id> (with summary.json and run folders)")
    alloy.add_argument("--out", default="alloy_missions", help="missions are written to <out>/<scene>-<run>/")
    alloy.add_argument("--video-hz", type=float, default=10.0, help="review camera frame rate in the MCAP (0: none)")
    alloy.add_argument("--upload", action="store_true", help="upload each mission to Alloy Storage (ALLOY_API_KEY in .env)")
    retry = commands.add_parser("alloy-failures", help="resume failed-run uploads and agent diagnoses")
    retry.add_argument("invocation", type=Path)
    args = parser.parse_args(argv)

    if args.command == "alloy-failures":
        from pipeline.alloy_failures import process_failures

        summary = json.loads((args.invocation / "summary.json").read_text())
        return 0 if process_failures(args.invocation, summary) else 1

    if args.command == "alloy":
        from pipeline.alloy_export import export_invocation, upload_mission

        for mission in export_invocation(Path(args.invocation), Path(args.out), args.video_hz):
            size = mission.mcap.stat().st_size / 2**20
            print(f"alloy   {mission.folder}  ({size:.1f} MiB)  {mission.metadata['diagnosis_summary']}")
            if args.upload:
                uploaded = upload_mission(mission)
                if uploaded.get("already_uploaded"):
                    print(f"upload  {uploaded['prefix']}  already uploaded (same export)")
                else:
                    print(f"upload  {uploaded['prefix']}  ({len(uploaded['keys'])} files, {uploaded['bytes'] / 2**20:.1f} MiB)")
        return 0
    if args.command == "ingest":
        return _ingest(args)
    if args.command == "build":
        build(args.spec)
        return 0
    if args.command == "push":
        push(args.spec)
        return 0
    if args.command == "check":
        asset, version = push(args.spec)
        return 0 if scene_check(asset, version, args.timeout) else 1
    if args.command == "all":
        asset, version = push(args.spec)
    else:
        _, asset, version = build(args.spec)
    scenario = load_spec(args.spec).scenario
    summary = evaluate(scenario, asset, version, args.seeds, args.jitter, args.timeout, args.drop_pattern)
    return 0 if all(r["outcome"].endswith("passed") for r in summary["runs"]) else 1


def _ingest(args) -> int:
    from pipeline.ingest import IngestError, ingest_capture

    try:
        result = ingest_capture(
            args.capture, sidecar=args.sidecar, robot=args.robot,
            targets=[t.strip() for t in args.targets.split(",") if t.strip()] if args.targets else None,
        )
    except IngestError as error:
        print(f"ingest  REJECTED: {error}", file=sys.stderr)
        return 2
    print(f"ingest  {args.capture} -> {result.usd_path}  version {result.version}  ({result.scenario})")
    for warning in result.warnings:
        print(f"  warn  {warning}")
    print(f"report  {result.report_path}")
    if not (args.push or args.check or args.eval):
        return 0
    asset, version = publish(
        result.usd_path, f"{ASSET_PREFIX}/{result.name}", result.version, f"Ingested from {Path(args.capture).name}"
    )
    if (args.check or args.eval) and not scene_check(asset, version, args.timeout):
        return 1
    if args.eval:
        summary = evaluate(result.scenario, asset, version, args.seeds, args.jitter, args.timeout, args.drop_pattern)
        return 0 if all(r["outcome"].endswith("passed") for r in summary["runs"]) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

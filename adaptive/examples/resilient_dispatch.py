"""Run adaptive.examples.antioch_pilot unchanged, surviving one known Antioch SDK failure.

When the SDK resends an already-admitted robot-run submission, the platform refuses the resend
(antioch.errors.Conflict: "submission replay changes the member at position 0: idempotency key
'<invocation>:scenario:0' belongs to another scenario submission") and the runner would crash while the
admitted run keeps going. This wrapper re-attaches to that admitted invocation instead of crashing, checks
that its runs are for the same scenario, scene asset and version, and returns the same summary the pinned
evaluate() builds, marked "reattached". No new run is submitted. All arguments go to the runner:

    python resilient_dispatch.py live/batch.json --pipeline-root <checkout> [--pilot-three] --results-dir <dir> --dispatch
"""

import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[sys.argv.index("--pipeline-root") + 1]).expanduser().resolve()
sys.path.insert(0, str(ROOT))
sys.path.insert(1, os.getcwd())

import antioch  # noqa: E402
import pipeline.__main__ as pinned  # noqa: E402

original_evaluate = pinned.evaluate


def evaluate(scenario, asset, version, seeds, jitter, timeout, drop_patterns):
    try:
        return original_evaluate(scenario, asset, version, seeds, jitter, timeout, drop_patterns)
    except antioch.errors.Conflict as exc:
        match = re.search(r"idempotency key '([0-9a-f]+):scenario:\d+' belongs to another scenario submission", str(exc))
        if not match:
            raise
        invocation = match.group(1)
    print(f"eval    SDK resend refused; re-attaching to admitted invocation {invocation} (no new run)", flush=True)
    with antioch.Client() as client:
        outcome = client.submission(invocation).wait()
        runs = []
        for run in outcome.runs:
            results = run.results or {}
            if (run.scenario, results.get("scene_asset"), results.get("scene_version")) != (scenario, asset, version):
                raise RuntimeError(f"invocation {invocation} is not this environment's robot run") from None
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
        out_dir = Path("outputs") / invocation
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            client.scenario.download(invocation_id=invocation, output=out_dir)
        except Exception as error:  # noqa: BLE001 - as in evaluate(): the summary is useful without artifacts
            print(f"warning: artifact download failed: {error}", file=sys.stderr)
    for r in runs:
        r["video"] = pinned.ensure_video(out_dir / r["run_id"])
    summary = {"scene_asset": asset, "scene_version": version, "invocation_id": invocation, "runs": runs,
               "reattached": {"reason": "SDK resend of the admitted submission was refused (Conflict); "
                              "re-attached to the admitted invocation without a new submission",
                              "invocation_id": invocation}}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    pinned.print_table(runs)
    return summary


pinned.evaluate = evaluate
from adaptive.examples.antioch_pilot import main  # noqa: E402

sys.argv = ["adaptive.examples.antioch_pilot", *sys.argv[1:]]
main()

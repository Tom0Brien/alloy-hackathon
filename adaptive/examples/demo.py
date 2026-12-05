"""Run two adaptive evaluation batches with labelled synthetic feedback."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", help="new directory for the two batches")
    args = parser.parse_args()
    if args.output is not None:
        out = args.output.resolve()
        out.mkdir(parents=True, exist_ok=False)
    else:
        out = Path(mkdtemp(prefix="adaptive-demo-"))

    scene = Path(__file__).with_name("inspection.json")
    generator = [sys.executable, "-m", "adaptive", str(scene)]
    settings = ["--offline", "--policy-version", "fixture-v1", "--count", "200", "--seed", "18"]
    previous = []
    for name in ("initial", "adapted"):
        folder = out / name
        subprocess.run([*generator, str(folder), *settings, *previous], check=True)
        manifest = folder / "batch.json"
        feedback = out / f"{name}-synthetic-feedback.json"
        subprocess.run([sys.executable, "-m", "adaptive.examples.fixture_feedback",
                        str(manifest), str(feedback)], check=True)
        rows = json.loads(feedback.read_text(encoding="utf-8"))
        failures = sum(row["success"] is False for row in rows)
        plan = json.loads(manifest.read_bytes())["experiment"]
        print(f"{name} {plan['purpose']} {plan['hypotheses']} | {failures}/{len(rows)} synthetic failures", flush=True)
        previous = ["--previous", str(manifest), "--feedback", str(feedback)]
    print(f"Results saved in {out}")


if __name__ == "__main__":
    main()

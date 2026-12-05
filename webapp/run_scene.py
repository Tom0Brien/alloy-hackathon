"""Evaluate one scenario on Antioch from its captured-geometry USD.

    python webapp/run_scene.py runs/<batch>/env-....usda runs/<batch>/env-....json --seeds 1 [--jitter 0.01]

The variation designer writes each scenario twice: a spec (.json) and a USD that keeps the reconstructed
capture (laptop base and lid, mugs, notebooks as captured) with only the targets moved. `pipeline all <spec>`
rebuilds the scene from the spec, where every other object is a box; this publishes the USD instead, as
`pipeline ingest --eval` does for a capture, and evaluates it with the spec's scenario and robot.
Output matches `pipeline all` (built / pushed / eval / summary lines), so the web app reads it the same way.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.__main__ import ASSET_PREFIX, evaluate, publish  # noqa: E402
from pipeline.build_scene import scene_version  # noqa: E402
from pipeline.spec import load_spec  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("usd")
    parser.add_argument("spec")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--jitter", type=float, default=0.0)
    parser.add_argument("--timeout", default="15m")
    parser.add_argument("--drop-pattern", nargs="+", choices=["spread", "center"], default=[])
    args = parser.parse_args()
    spec = load_spec(args.spec)
    usd = Path(args.usd)
    version = scene_version(usd)
    print(f"built   {usd}  version {version}  (captured geometry)", flush=True)
    asset, version = publish(usd, f"{ASSET_PREFIX}/{spec.name}", version, f"Web app scenario {spec.name} (captured geometry)")
    summary = evaluate(spec.scenario, asset, version, args.seeds, args.jitter, args.timeout, args.drop_pattern)
    return 0 if all(r["outcome"].endswith("passed") for r in summary["runs"]) else 1


if __name__ == "__main__":
    sys.exit(main())

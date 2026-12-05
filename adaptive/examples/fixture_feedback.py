"""Generate synthetic outcomes for the inspection fixture to exercise the batch interface."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    batch = json.loads(args.batch.read_text(encoding="utf-8"))
    records = []
    for row in batch["environments"]:
        separation = row["features"]["distance/marker/panel"]
        records.append(dict(environment_id=row["environment_id"], source="synthetic inspection fixture",
                            policy_version="fixture-v1", status="completed", success=separation >= 0.95))
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(records, output, indent=2)


if __name__ == "__main__":
    main()

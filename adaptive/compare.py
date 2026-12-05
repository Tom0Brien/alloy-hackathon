"""Compare two equal-budget follow-up batches on the same scene and policy."""

import argparse
import json
from collections import Counter

from adaptive.__main__ import read
from adaptive.adapters.feedback import join_team_results, normalise_feedback
from adaptive.report import summarise


def describe(batch, files):
    rows = join_team_results(batch, normalise_feedback([read(path) for path in files]))
    ids = {e["environment_id"] for e in batch["environments"]}
    stress = [r for r in rows if r["cohort"] == "adaptive_stress"]
    if Counter(r["environment_id"] for r in stress) != Counter(sorted(ids)):
        raise ValueError("budget comparison requires one recorded attempt per generated ID")
    report = summarise(batch, rows)
    conditions = report["adaptive_stress"].values()
    scored = sum(g["eligible_attempts"] for g in conditions)
    failures = scored - sum(g["successes"] for g in conditions)
    versions = {r.get("policy_version") for r in rows if r.get("policy_version")}
    if versions - {batch["policy_version"]}:
        raise ValueError("result policy differs from batch policy")
    return dict(attempts=len(stress), scored=scored, task_failures=failures,
                failures_per_attempt=failures / len(stress), conditions=report,
                generation=batch["generation"], factors=dict(Counter(e["factor"] or "baseline" for e in batch["environments"])),
                findings=batch.get("findings", {}), sources=sorted({r["source"] for r in stress}),
                controller_modes=sorted({r["controller_mode"] for r in stress if r.get("controller_mode")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adaptive")
    parser.add_argument("random")
    parser.add_argument("--adaptive-results", nargs="+", required=True)
    parser.add_argument("--random-results", nargs="+", required=True)
    args = parser.parse_args()
    a, b = read(args.adaptive), read(args.random)
    if (not a.get("policy_version") or a["scene_key"] != b["scene_key"] or a["policy_version"] != b["policy_version"]
            or len(a["environments"]) != len(b["environments"])):
        parser.error("comparison requires the same baseline, named policy and number of attempts")
    adaptive, random = describe(a, args.adaptive_results), describe(b, args.random_results)
    if adaptive["sources"] != random["sources"] or adaptive["controller_modes"] != random["controller_modes"] or len(adaptive["controller_modes"]) > 1:
        parser.error("source or controller mode differs across arms")
    print(json.dumps(dict(adaptive=adaptive, random=random), indent=2))


if __name__ == "__main__":
    main()

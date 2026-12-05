"""Descriptive attempt-level outcomes, separated by sampling source and condition."""

from collections import Counter

from adaptive.adapters.feedback import outcome_category


def summarise(batch, feedback):
    conditions = {r["environment_id"]: r["factor"] or "baseline" for r in batch["environments"]}
    groups = {}
    for row in feedback:
        cohort = row.get("cohort", "adaptive_stress")
        key = row["environment_id"]
        if cohort not in {"adaptive_stress", "representative_held_out"}:
            raise ValueError(f"unknown sampling source {cohort!r}")
        if cohort == "adaptive_stress" and key not in conditions:
            continue
        if cohort == "representative_held_out" and key in conditions:
            raise ValueError("adaptive environment labelled as held out")
        label = row.get("condition") or conditions.get(key, "unspecified")
        counts = groups.setdefault((cohort, label), Counter())
        counts[outcome_category(row)] += 1
        if row.get("evidence_conflict"):
            counts["evidence_conflicts"] += 1
    result = {"adaptive_stress": {}, "representative_held_out": {}}
    for (cohort, label), counts in groups.items():
        eligible = counts["successes"] + counts["failure_on_feasible"] + counts["failure_attribution_unknown"]
        result[cohort][label] = dict(counts, eligible_attempts=eligible, successes=counts["successes"],
                                     success_rate=counts["successes"] / eligible if eligible else None)
    return result

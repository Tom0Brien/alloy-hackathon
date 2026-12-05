"""Condition-level screening and a JSON evidence ledger for one fixed evaluation."""

from collections import Counter, defaultdict
from copy import deepcopy
from math import sqrt
from statistics import mean

from adaptive.adapters.feedback import outcome_category
from adaptive.core import digest

SCORED = {"successes", "failure_on_feasible", "failure_attribution_unknown"}
MIN_CONDITIONS = 6
MIN_GAP = 0.24
CO_MOVEMENT = 0.9


def condition_key(changes):
    # Equivalent primitive edits share a condition, even across seeds and factor aliases.
    def rounded(value):
        if isinstance(value, list):
            return [rounded(v) for v in value]
        if type(value) in (int, float):
            return round(float(value), 10) or 0
        return value
    return digest(sorted((r["entity"], r["field"], rounded(r["value"])) for r in changes))


def ranks(values):
    positions = defaultdict(list)
    for i, value in enumerate(sorted(values)):
        positions[value].append(i)
    average = {value: mean(indices) for value, indices in positions.items()}
    return [average[v] for v in values]


def rank_correlation(a, b):
    x, y = mean(a), mean(b)
    norm = sqrt(sum((v-x)**2 for v in a) * sum((w-y)**2 for w in b))
    return sum((v-x)*(w-y) for v, w in zip(a, b)) / norm if norm else 0


def screen(conditions):
    """One vote per realised layout. Replicates estimate its success fraction."""
    data = []
    totals = Counter()
    for condition in conditions:
        totals.update(v["outcome"] for v in condition["attempts"].values())
        outcomes = [v["outcome"] == "successes" for v in condition["attempts"].values() if v["outcome"] in SCORED]
        if outcomes:
            data.append((condition, mean(outcomes), len(outcomes)))
    successes = sum(round(rate * n) for _, rate, n in data)
    failures = sum(n for _, _, n in data) - successes
    summary = dict(conditions=len(data), insufficient_conditions=len(data) < MIN_CONDITIONS,
                   successes=successes, failures=failures, outcomes=dict(totals),
                   mixed_conditions=sum(0 < rate < 1 for _, rate, _ in data))
    if not data:
        return dict(summary, status="inconclusive" if totals else "untested")
    if not failures:
        return dict(summary, status="no_observed_weakness")
    if not successes:
        return dict(summary, status="inconclusive", all_failed=len(data))
    if len(data) < MIN_CONDITIONS:
        return dict(summary, status="inconclusive")
    keys = set.intersection(*(set(c["features"]) for c, _, _ in data))
    # The recipe parameter is the intervention coordinate, never a rival physical mechanism.
    keys.discard("parameter")
    numeric = {k: [c["features"][k] for c, _, _ in data] for k in sorted(keys)}
    numeric = {k: values for k, values in numeric.items() if len(set(values)) > 1}
    if not numeric:
        numeric = {"parameter": [c["parameter"] for c, _, _ in data]}
    contrasts = {}
    for key, values in numeric.items():
        ordered = sorted(range(len(data)), key=values.__getitem__)
        mid = len(ordered)//2
        if values[ordered[mid-1]] == values[ordered[mid]]:
            continue
        groups = [ordered[:mid], ordered[mid:]]
        rates = [mean(data[i][1] for i in group) for group in groups]
        gap = abs(rates[0]-rates[1])
        if gap <= MIN_GAP:
            continue
        arms = [[min(values[i] for i in group), max(values[i] for i in group)] for group in groups]
        contrasts[key] = dict(gap=gap, success_rates=rates, counts=list(map(len, groups)),
                              attempts=[sum(data[i][2] for i in g) for g in groups], bands=arms)
    if not contrasts:
        return dict(summary, status="inconclusive")
    # Every passing contrast is a candidate. Also retain unscreenable ties/co-moving measurements.
    ranked = {k: ranks(v) for k, v in numeric.items()}
    rivals = sorted(k for k in ranked if k in contrasts or any(
        abs(rank_correlation(ranked[k], ranked[t])) >= CO_MOVEMENT for t in contrasts))
    result = dict(summary, status="confounded" if len(rivals) > 1 else "exploratory_association",
                  competing_features=rivals, contrasts={k: contrasts[k] for k in rivals if k in contrasts})
    if len(rivals) == 1:
        ordered = sorted((c["parameter"], rate) for c, rate, _ in data)
        pairs = [(b-a, a, b) for (a, left), (b, right) in zip(ordered, ordered[1:])
                 if left in (0, 1) and right in (0, 1) and left != right and a < b]
        if pairs:
            result["bracket"] = list(min(pairs)[1:])
        key = rivals[0]
        c = contrasts[key]
        low, high = c["bands"][c["success_rates"].index(min(c["success_rates"]))]
        result.update(feature=key, low=low, high=high, success_rates=c["success_rates"], counts=c["counts"])
    return result


def empty_ledger(scene_key, task, policy_version, controller_mode=None):
    return dict(version=1, scope=dict(scene_key=scene_key, task=task, policy_version=policy_version,
                                      controller_mode=controller_mode), hypotheses={}, conditions={},
                experiments=[], confirmations={})


def reconsider(ledger, capabilities):
    """Expose exact capability matches without interpreting free-text hypotheses as evidence."""
    for key, entry in ledger["hypotheses"].items():
        if entry["status"] not in {"unsupported", "available_for_testing"}:
            continue
        if key in capabilities:
            entry["prior_limitation"] = entry["rationale"]
            entry.update(status="untested", rationale="A validated intervention is now available.")
            continue
        name = key.removeprefix("proposal/")
        matches = sorted(k for k, cap in capabilities.items() if name in {k, cap["op"]})
        if matches:
            entry.update(status="available_for_testing", executable_factors=matches)
        elif entry.pop("executable_factors", None) is not None:
            entry["status"] = "unsupported"


def register(ledger, recipes, unsupported=None):
    for r in recipes:
        entry = ledger["hypotheses"].setdefault(r["factor"], {"status": "untested"})
        if entry["status"] == "unsupported":
            entry.update(prior_limitation=entry["rationale"], status="untested", rationale=r["rationale"])
        entry.setdefault("rationale", r.get("hypothesis_rationale", r["rationale"]))
        if r.get("hypothesis_feature"):
            entry.setdefault("proposed_feature", r["hypothesis_feature"])
        entry["operation"] = {k: r[k] for k in ("op", "entity", "axis", "property", "gains", "pair", "asset", "count", "support", "region") if k in r}
    for key, reason in (unsupported or {}).items():
        ledger["hypotheses"].setdefault(key, dict(status="unsupported", rationale=reason, operation=None))


def update_ledger(batch, feedback, scope):
    ledger = deepcopy(batch.get("hypothesis_ledger") or empty_ledger(**scope))
    if ledger["version"] != 1:
        raise ValueError("unknown hypothesis ledger version")
    if ledger["conditions"] and scope["policy_version"] is None:
        raise ValueError("accumulating unversioned feedback requires a bound policy; start a versioned experiment")
    for k, value in scope.items():
        previous = ledger["scope"][k]
        if previous != value and (previous is not None or ledger["conditions"]):
            raise ValueError(f"ledger {k} differs from feedback scope")
        ledger["scope"][k] = value
    register(ledger, batch["recipes"], batch.get("unsupported"))
    envs = {e["environment_id"]: e for e in batch["environments"]}
    old_conditions = set(ledger["conditions"])
    run_conditions = {a["run_id"]: key for key, c in ledger["conditions"].items()
                      for a in c["attempts"].values() if a["run_id"]}
    anonymous = Counter()
    sources = set(ledger.get("sources", []))
    recent, nominal = Counter(), Counter()
    for row in feedback:
        if row.get("cohort", "adaptive_stress") != "adaptive_stress" or row.get("environment_id") not in envs:
            continue
        env = envs[row["environment_id"]]
        key = condition_key(env["changes"])
        record = ledger["conditions"].setdefault(key, dict(factors={}, features=env["features"], attempts={}))
        if env["factor"]:
            record["factors"][env["factor"]] = env["parameter"]
        source = row.get("source", "unspecified")
        sources.add(source)
        if len(sources) > 1 and "Antioch fixed-policy run" in sources:
            raise ValueError("owner results and other evidence sources require separate ledgers")
        outcome = outcome_category(row)
        if (scope["policy_version"] and row.get("policy_version") != scope["policy_version"]):
            outcome = "unscored"
        recent[outcome] += 1
        if not env["factor"]:
            nominal[outcome] += 1
        attempt = dict(environment_id=env["environment_id"], scene_version=env.get("scene_version"),
                       source=source, outcome=outcome, observed_success=row.get("success"), feasibility=row.get("feasibility"),
                       factor=env["factor"], run_id=row.get("run_id"), binding_issue=row.get("binding_issue"),
                       evidence=row.get("feasibility_evidence"), evidence_issues=row.get("evidence_issues", []))
        # Without a run ID identical rows in one import are distinguishable, replay is idempotent.
        uid = row.get("run_id")
        if not uid:
            signature = digest(attempt)
            anonymous[signature] += 1
            uid = f"anonymous-{signature}-{anonymous[signature]}"
        if row.get("run_id") and run_conditions.setdefault(uid, key) != key:
            raise ValueError("run ID reused for another condition")
        old = record["attempts"].setdefault(uid, attempt)
        if old != attempt:
            raise ValueError("run ID reused with different evidence")
    ledger["sources"] = sorted(sources)
    plan = batch.get("experiment", {})
    confirmation = evaluate_confirmation(plan, envs, ledger, old_conditions)
    if confirmation:
        key = digest([plan["comparison"], sorted(envs)])
        ledger["confirmations"].setdefault(confirmation["factor"], {})[key] = confirmation
    history = dict(purpose=plan.get("purpose", "explore"), factors=[r["factor"] for r in batch["recipes"]],
                   environment_ids=list(envs))
    history.update(outcomes_received=dict(recent), nominal_outcomes=dict(nominal))
    if plan.get("subject"):
        history["subject"] = plan["subject"]
    if plan.get("requested_contrast"):
        history["contrast"] = plan["requested_contrast"]
    if history not in ledger["experiments"]:
        ledger["experiments"].append(history)
    findings = {}
    for factor, entry in ledger["hypotheses"].items():
        if entry["status"] in {"unsupported", "available_for_testing"}:
            continue
        samples = [dict(c, parameter=c["factors"][factor]) for c in ledger["conditions"].values()
                   if factor in c["factors"]]
        result = screen(samples)
        for field in ("contrasts", "competing_features", "feature", "low", "high", "counts", "success_rates", "all_failed", "bracket"):
            entry.pop(field, None)
        entry.update(result)
        entry["tested_range"] = ([min(c["parameter"] for c in samples), max(c["parameter"] for c in samples)]
                                 if samples else None)
        entry["environment_ids"] = sorted({a["environment_id"] for c in samples for a in c["attempts"].values()})
        checks = list(ledger["confirmations"].get(factor, {}).values())
        if checks and result["status"] != "confounded":
            matching = [c for c in checks if c["declaration"]["feature"] == result.get("feature")]
            statuses = {c["status"] for c in matching} - {"inconclusive"}
            if not statuses and result["status"] == "inconclusive" and checks[-1]["status"] == "contradicted":
                statuses.add("contradicted")
            if matching and "supported_by_fresh_confirmation" in statuses and result.get("success_rates"):
                current = result["success_rates"]
                if any(c["status"] == "supported_by_fresh_confirmation" and
                       (current[1] - current[0]) * c["declaration"]["expected_sign"] <= 0 for c in matching):
                    statuses.add("contradicted")
            if statuses:
                entry["status"] = statuses.pop() if len(statuses) == 1 else "contradicted"
        if result["outcomes"]:
            findings[factor] = dict(result, status=entry["status"])
    return ledger, findings


def evaluate_confirmation(plan, envs, ledger, prior):
    declaration = plan.get("comparison")
    if plan.get("purpose") != "confirm" or not declaration:
        return None
    factor, feature = declaration["factor"], declaration["feature"]
    entry = ledger["hypotheses"].get(factor, {})
    contrast = entry.get("contrasts", {}).get(feature)
    if (entry.get("status") != "exploratory_association" or not contrast or contrast["bands"] != declaration["bands"]
            or declaration["expected_sign"] != (1 if contrast["success_rates"][1] > contrast["success_rates"][0] else -1)):
        return dict(factor=factor, declaration=declaration, status="inconclusive", counts=[0, 0],
                    success_rates=[None, None], reason="Declaration does not match the prior exploratory contrast.")
    arms = [[], []]
    fresh = set()
    for env in envs.values():
        key = condition_key(env["changes"])
        if env["factor"] != factor or key in fresh or key in prior or key not in ledger["conditions"]:
            continue
        value = env["features"].get(feature)
        if value is None:
            continue
        for i, (low, high) in enumerate(declaration["bands"]):
            if low <= value <= high:
                attempts = ledger["conditions"][key]["attempts"].values()
                labels = [a["outcome"] == "successes" for a in attempts if a["outcome"] in SCORED]
                if labels:
                    arms[i].append(mean(labels))
                    fresh.add(key)
    counts = list(map(len, arms))
    rates = [mean(arm) if arm else None for arm in arms]
    status = "inconclusive"
    if min(counts) >= max(2, declaration["minimum_per_arm"]):
        direction = (rates[1] - rates[0]) * declaration["expected_sign"]
        if direction > MIN_GAP:
            status = "supported_by_fresh_confirmation"
        elif direction < -MIN_GAP:
            status = "contradicted"
    return dict(factor=factor, declaration=declaration, counts=counts, success_rates=rates, status=status)


def legacy_findings(findings):
    """The original frontend accepts exactly a single measured contrast or an all-failed count."""
    legacy = {}
    for factor, finding in findings.items():
        if finding.get("all_failed") and finding["conditions"] >= MIN_CONDITIONS:
            legacy[factor] = {"all_failed": finding["all_failed"]}
        elif finding.get("feature") and finding["status"] in {"exploratory_association", "supported_by_fresh_confirmation"}:
            legacy[factor] = {k: finding[k] for k in ("feature", "low", "high", "success_rates", "counts")}
    return legacy

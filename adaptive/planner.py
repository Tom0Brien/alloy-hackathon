"""Select the next question, then allocate a small fixed-policy simulation budget."""

from collections import Counter
from copy import deepcopy

from adaptive.core import check_recipe, measure, realise
from adaptive.evidence import SCORED


def direction(cap):
    if cap["op"] == "scale_property":
        return {(cap["entity"], cap["property"]): 1}
    if cap["op"] == "translate":
        return {(cap["entity"], cap["axis"]): 1}
    return {(entity, axis): gain for entity, gains in cap["gains"].items()
            for axis, gain in enumerate(gains) if gain}


def add_direction(basis, cap):
    """Reject aliases and linear combinations of directions already allocated."""
    vector = direction(cap)
    for unit in basis:
        dot = sum(v * unit.get(k, 0) for k, v in vector.items())
        vector = {k: vector.get(k, 0) - dot * unit.get(k, 0) for k in vector.keys() | unit.keys()}
    norm = sum(v*v for v in vector.values())**0.5
    if norm < 1e-8:
        return False
    basis.append({k: v/norm for k, v in vector.items()})
    return True


def observed(ledger, factor):
    values = {}
    for condition in ledger["conditions"].values():
        if factor not in condition["factors"]:
            continue
        labels = {a["outcome"] == "successes" for a in condition["attempts"].values() if a["outcome"] in SCORED}
        if labels:
            values[condition["factors"][factor]] = labels
    return values


def declaration(factor, entry):
    contrast = entry["contrasts"][entry["feature"]]
    return dict(factor=factor, feature=entry["feature"], bands=contrast["bands"],
                expected_sign=1 if contrast["success_rates"][1] > contrast["success_rates"][0] else -1,
                minimum_per_arm=2)


def recommend(scene, ledger, count, max_factors=None):
    if count < 1 or (max_factors is not None and max_factors < 1):
        raise ValueError("positive simulation budget and factor cap required")
    entries = ledger["hypotheses"]
    factors = list(scene.capabilities)
    # Reserve a control and normally allocate at least three varied slots per mechanism.
    limit = min(max_factors or 2, max(1, (count - (count+9)//10)//3))
    plan = dict(purpose="explore", rationale="Compare distinct permitted edits against the nominal control.",
                eligible_factors=factors, maximum_factors=limit, requested_budget=count, limitations=[],
                scope=dict(ledger["scope"]), feedback_sources=list(ledger.get("sources", [])))
    if not factors:
        plan["limitations"].append("No executable variation is declared for this scene.")
        return plan
    history = ledger["experiments"]
    eligible = [a["outcome"] for c in ledger["conditions"].values() for a in c["attempts"].values()
                if a["outcome"] in SCORED]
    baseline = next((c for c in ledger["conditions"].values() if not c["factors"]), {})
    plan["baseline_outcomes"] = dict(Counter(a["outcome"] for a in baseline.get("attempts", {}).values()))
    if not eligible:
        if {"environment_infeasible", "invalid_environment"} & plan["baseline_outcomes"].keys():
            plan.update(purpose="diagnose", eligible_factors=[], rationale="Resolve the independently flagged baseline before dispatch.")
        if ledger["conditions"]:
            plan["limitations"].append("No scorable policy outcomes. Check result bindings and independent evidence.")
        return plan
    latest = history[-1].get("outcomes_received", {}) if history else {}
    recent_nominal = history[-1].get("nominal_outcomes", {}) if history else {}
    recent_uniform_failure = "successes" not in latest and any(recent_nominal.get(k) for k in SCORED - {"successes"})
    if "successes" not in eligible or recent_uniform_failure:
        plan.update(purpose="diagnose", rationale="Check nominal execution and probe closer to the trusted baseline.",
                    maximum_factors=1)
        plan["limitations"].append("Uniform failure does not establish physical infeasibility.")
        return plan
    active = [k for k in factors if k in entries]
    # Prioritise unresolved mechanisms, then alternate equally supported hypotheses across rounds.
    uses = {f: sum(f in e["factors"] for e in history) for f in active}
    active.sort(key=lambda f: uses[f])
    for factor in active:
        e = entries[factor]
        if e["status"] != "confounded":
            continue
        basis = []
        add_direction(basis, scene.capabilities[factor])
        baseline = measure(scene.entities)
        alternatives = []
        for key in factors:
            cap = scene.capabilities[key]
            if not add_direction(list(basis), cap):
                continue
            for endpoint in cap["range"]:
                projected = measure(realise(scene, key, endpoint)[0])
                if any(abs(projected.get(f, 0) - baseline.get(f, 0)) > 1e-9 for f in e["competing_features"]):
                    alternatives.append(key)
                    break
        used_probes = {k for h in history if h.get("purpose") == "discriminate"
                       and h.get("subject") == factor for k in h["factors"]}
        probe_bases = []
        for previous in used_probes:
            basis_for_probe = []
            add_direction(basis_for_probe, scene.capabilities[previous])
            probe_bases.append(basis_for_probe)
        alternatives = [k for k in alternatives if all(add_direction(list(b), scene.capabilities[k]) for b in probe_bases)]
        if not alternatives and (used_probes or any(not entries.get(k, {}).get("conditions")
                                                    and k != factor and add_direction(list(basis), scene.capabilities[k])
                                                    for k in factors)):
            plan["limitations"].append(f"No remaining independent contrast for {factor}.")
            continue
        plan.update(purpose="discriminate", subject=factor, eligible_factors=alternatives,
                    competing_features=e["competing_features"], maximum_factors=1,
                    rationale="Probe a different primitive direction and inspect whether the competing features decouple.")
        plan["limitations"].append("No matched contrast is certified. Record co-movement before interpreting this probe."
                                   if alternatives else "No independent edit direction is available to separate these explanations.")
        return plan
    for factor in active:
        e = entries[factor]
        if e["status"] in {"supported_by_fresh_confirmation", "confounded", "no_observed_weakness"}:
            continue
        values = observed(ledger, factor)
        last = next((h for h in reversed(history) if factor in h["factors"]), {})
        if e.get("mixed_conditions") and last.get("purpose") != "confirm":
            repeated = [v for v, labels in values.items() if len(labels) > 1]
            if repeated:
                plan.update(purpose="confirm", subject=factor, eligible_factors=[factor], repeats=repeated,
                            rationale="Repeat inconsistent conditions to measure within-condition variability.")
                return plan
        if (e["status"] == "exploratory_association" and last.get("purpose") == "bracket"
                and count >= 5):
            comparison = declaration(factor, e)
            plan.update(purpose="confirm", subject=factor, eligible_factors=[factor], comparison=comparison,
                        rationale="Test the predeclared direction on fresh configurations in both observed feature bands.")
            return plan
        if e["status"] == "exploratory_association" and e.get("bracket"):
            plan.update(purpose="bracket", subject=factor, eligible_factors=[factor], interval=e["bracket"],
                        rationale="Test intermediate conditions between adjacent observations with opposite outcomes.")
            return plan
    untested = [k for k in factors if not entries.get(k, {}).get("conditions")]
    tested_basis, individual_directions = [], []
    for k in active:
        if entries[k].get("conditions"):
            add_direction(tested_basis, scene.capabilities[k])
            unit = []
            add_direction(unit, scene.capabilities[k])
            individual_directions.append(unit)
    novel = [k for k in untested if add_direction(list(tested_basis), scene.capabilities[k])]
    new_probes = [k for k in untested if all(add_direction(list(b), scene.capabilities[k]) for b in individual_directions)]
    if novel or new_probes:
        plan.update(eligible_factors=novel or new_probes, rationale="Explore an untested permitted intervention.")
    elif active:
        plan["rationale"] = "Sample previously untested conditions within the permitted ranges."
        tested = [k for k in active if entries[k].get("conditions")]
        priorities = {k: (entries[k]["status"] == "supported_by_fresh_confirmation", entries[k]["conditions"]) for k in tested}
        if priorities:
            minimum = min(priorities.values())
            plan["eligible_factors"] = [k for k in tested if priorities[k] == minimum]
    return plan


def allocate(scene, plan, suggestions, ledger):
    by_key = {r["factor"]: r for r in suggestions}
    eligible = plan["eligible_factors"]
    # The model ranks plausible interventions. Its response cannot override evidence gates or QA.
    keys = [k for k in by_key if k in eligible] + [k for k in eligible if k not in by_key]
    chosen, basis = [], []
    for key in keys:
        cap = scene.capabilities[key]
        if not add_direction(basis, cap):
            continue
        r = deepcopy(by_key.get(key) or dict(factor=key, range=list(cap["range"]),
                                             rationale=plan["rationale"], selection="planner"))
        r.pop("focus", None)
        r.pop("weight", None)
        if plan["purpose"] in {"bracket", "confirm", "diagnose"}:
            # Execute the declared comparison against the authorised operating range.
            r["range"] = list(cap["range"])
        if plan["purpose"] != "explore":
            r["hypothesis_rationale"] = r.get("hypothesis_rationale", r["rationale"])
            r["rationale"] = plan["rationale"]
        if plan.get("interval"):
            r["range"] = list(plan["interval"])
        if plan["purpose"] == "diagnose":
            neutral = 1 if cap["op"] == "scale_property" else 0
            lo, hi = cap["range"]
            nearest = min(hi, max(lo, neutral))
            r["range"] = [(lo+nearest)/2, (hi+nearest)/2]
        if plan["purpose"] == "explore" and ledger["conditions"]:
            lo, hi = r["range"]
            tested = {v for v in observed(ledger, key) if lo < v < hi}
            if tested:
                points = sorted({lo, hi, *tested})
                _, a, b = max((b-a, a, b) for a, b in zip(points, points[1:]))
                r["range"] = [a, b]
        check_recipe(scene, r)
        r.update({k: v for k, v in cap.items() if k in {"op", "entity", "axis", "property", "gains", "pair"}})
        if "hypothesis_feature" not in r:
            feature = "parameter"
            if cap["op"] == "scale_property":
                feature = f"property/{cap['entity']}/{cap['property']}"
            elif cap["op"] == "separation":
                feature = "distance/" + "/".join(sorted(cap["pair"]))
            r["hypothesis_feature"] = feature
        chosen.append(r)
        if len(chosen) >= plan["maximum_factors"]:
            break
    plan["hypotheses"] = [r["factor"] for r in chosen]
    if plan["purpose"] == "discriminate":
        plan["requested_contrast"] = dict(vary_one_of=plan["competing_features"],
                                          hold_others_approximately_fixed=True, probe_operations=plan["hypotheses"])
    return chosen


def review_suggestion(plan, suggestion, ledger):
    if not isinstance(suggestion, dict):
        return
    plan["model_suggestion"] = deepcopy(suggestion)
    for name in suggestion.get("unsupported_mechanisms", []):
        if isinstance(name, str) and name.strip():
            ledger["hypotheses"].setdefault("proposal/" + name, dict(status="unsupported", operation=None,
                rationale="Model-proposed mechanism without a validated executable mapping."))
    if (plan["purpose"] == "bracket" and suggestion.get("purpose") == "confirm" and plan["requested_budget"] >= 5):
        factor = plan["subject"]
        entry = ledger["hypotheses"][factor]
        plan.pop("interval")
        plan.update(purpose="confirm", rationale="Use fresh configurations to test the predeclared exploratory contrast.",
                    comparison=declaration(factor, entry))
    plan["model_purpose_accepted"] = plan["purpose"] == suggestion.get("purpose")


def describe_probe(plan, rows):
    if plan["purpose"] != "discriminate":
        return
    spans = {}
    for feature in plan["competing_features"]:
        values = [r["features"][feature] for r in rows if feature in r["features"]]
        if values:
            spans[feature] = [min(values), max(values)]
    plan["requested_contrast"].update(realised_feature_ranges=spans, certified_controlled=False)

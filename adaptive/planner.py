"""Select the next question, then allocate a small fixed-policy simulation budget."""

from collections import Counter
from copy import deepcopy

from adaptive.core import check_recipe, measure, realise, sampled_interval
from adaptive.evidence import SCORED


def direction(cap):
    if cap["op"] == "add_obstacle":
        return {("additional static obstacle", cap["support"]): 1}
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
                    eligible_factors=[k for k in factors if scene.capabilities[k]["op"] != "add_obstacle"], maximum_factors=1)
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
        endpoint_contrasts = {}
        subject = scene.capabilities[factor]
        original_movers = set(subject.get("gains", {subject["entity"]: None}))
        for key in factors:
            cap = scene.capabilities[key]
            if not add_direction(list(basis), cap):
                continue
            if cap["op"] == "add_obstacle":
                if any(cap["entity"] in f.split("/")[1:] for f in e["competing_features"]):
                    alternatives.append(key)
                continue
            for endpoint in cap["range"]:
                projected = measure(realise(scene, key, endpoint)[0])
                if any(abs(projected.get(f, 0) - baseline.get(f, 0)) > 1e-9 for f in e["competing_features"]):
                    alternatives.append(key)
                    # A single-endpoint probe can preserve the original mover and its other relationships.
                    same_relationship = (cap.get("pair") == subject["pair"] if subject["op"] == "separation"
                                         else any(f.split("/")[1:] == cap.get("pair")
                                                  for f in e["competing_features"] if f.startswith(("distance/", "footprint_gap/"))))
                    if (cap["op"] == "separation" and same_relationship
                            and original_movers.intersection(cap["pair"]) and set(cap["gains"]).isdisjoint(original_movers)):
                        measured = {f for f in e["competing_features"] if f in baseline and f in projected}
                        varied = {f for f in measured if abs(projected[f] - baseline[f]) > 1e-9}
                        if varied and measured - varied:
                            endpoint_contrasts[key] = dict(moving=sorted(cap["gains"]), fixed=sorted(original_movers),
                                varies=sorted(varied), holds=sorted(measured-varied))
                    break
        used_probes = {k for h in history if h.get("purpose") == "discriminate"
                       and h.get("subject") == factor for k in h["factors"]}
        probe_bases = []
        for previous in used_probes:
            basis_for_probe = []
            add_direction(basis_for_probe, scene.capabilities[previous])
            probe_bases.append(basis_for_probe)
        alternatives = [k for k in alternatives if all(add_direction(list(b), scene.capabilities[k]) for b in probe_bases)]
        preferred = [k for k in alternatives if k in endpoint_contrasts]
        if preferred:
            plan["endpoint_contrasts"] = {k: endpoint_contrasts[k] for k in preferred}
            # Other independent directions remain available if the physical contrast cannot be realised.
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


def placement_evidence(cap, ledger):
    links = {}
    successes = 0
    for condition in ledger["conditions"].values():
        successes += sum(a["outcome"] == "successes" for a in condition["attempts"].values())
    for key, entry in ledger["hypotheses"].items():
        if not entry.get("failures") or entry["status"] in {"contradicted", "unsupported"}:
            continue
        features = entry.get("competing_features", [])
        op = entry.get("operation") or {}
        if cap["entity"] in [op.get("entity"), *op.get("pair", [])] or any(
                cap["entity"] in feature.split("/")[1:] for feature in features):
            links[key] = dict(status=entry["status"], features=features, conditions=entry["conditions"],
                              successes=entry["successes"], failures=entry["failures"],
                              environment_ids=entry["environment_ids"])
    basis = "scoped_outcome_hypothesis" if links else "scene_and_task"
    if cap["region"] == "observed_hand_samples":
        basis = "successful_reference_execution"
    elif successes and not links:
        basis = "scene_and_task_with_prior_success"
    return dict(basis=basis,
                region_basis=cap["region"], reference=cap["entity"], related_hypotheses=links,
                scoped_successes=successes, sources=ledger.get("sources", []))


def enrichment_scope(scene, plan, ledger):
    """A requested insertion pilot still respects diagnosis and confirmation boundaries."""
    plan["operation_scope"] = "enrichment"
    available = [k for k, c in scene.capabilities.items() if c["op"] == "add_obstacle"]
    eligible = [k for k in plan["eligible_factors"] if k in available]
    if plan["purpose"] == "diagnose":
        eligible = []
        plan["limitations"].append("Resolve baseline diagnosis before adding obstacles.")
        plan["nominal_only"] = not ({"environment_infeasible", "invalid_environment"} & plan.get("baseline_outcomes", {}).keys())
    elif not eligible and available:
        plan["parent_purpose"] = plan["purpose"]
        plan.update(purpose="explore", rationale="Test a structural extension of the prior hypothesis; existing contrast bands apply only to their original edit.")
        for key in ("comparison", "interval", "repeats", "requested_contrast"):
            plan.pop(key, None)
        eligible = available
    if not eligible:
        plan["limitations"].append("No eligible executable static insertion.")
    related = [k for k in eligible if placement_evidence(scene.capabilities[k], ledger)["related_hypotheses"]]
    eligible = related or eligible
    observed_regions = [k for k in eligible if scene.capabilities[k]["region"] == "observed_hand_samples"]
    plan["eligible_factors"] = observed_regions or eligible


def allocate(scene, plan, suggestions, ledger, *, validate=None):
    by_key = {r["factor"]: r for r in suggestions}
    eligible = plan["eligible_factors"]
    # The model ranks plausible interventions. Its response cannot override evidence gates or QA.
    ranks = {key: recipe.get("proposal_rank", i) for i, (key, recipe) in enumerate(by_key.items(), 1)}
    keys = [k for k in by_key if k in eligible] + [k for k in eligible if k not in by_key]
    if plan.get("endpoint_contrasts"):
        keys.sort(key=lambda k: k not in plan["endpoint_contrasts"])
    chosen, basis = [], []
    for key in keys:
        cap = scene.capabilities[key]
        candidate_basis = list(basis)
        if not add_direction(candidate_basis, cap):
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
        if validate and (cap["op"] == "add_obstacle" or "layout_grant" in cap):
            def check(value):
                _, edits = realise(scene, key, value)
                validate(edits)
            neutral = None if cap["op"] == "add_obstacle" else 0
            interval, audit = sampled_interval(r["range"], check, neutral=neutral)
            audit.update(factor=key, selection="proposal" if key in by_key else "planner",
                         proposal_rank=ranks.get(key))
            plan.setdefault("geometry_checks", []).append(audit)
            if interval is None:
                continue
            r["range"] = interval
        basis = candidate_basis
        r.update({k: v for k, v in cap.items() if k in {"op", "entity", "axis", "property", "gains", "pair"}})
        if "hypothesis_feature" not in r:
            feature = "parameter"
            if cap["op"] == "scale_property":
                feature = f"property/{cap['entity']}/{cap['property']}"
            elif cap["op"] == "separation":
                feature = "distance/" + "/".join(sorted(cap["pair"]))
            elif cap["op"] == "add_obstacle":
                feature = "enrichment/reference_gap_m"
            r["hypothesis_feature"] = feature
        if key in plan.get("endpoint_contrasts", {}):
            contrast = plan["endpoint_contrasts"][key]
            r["rationale"] = ("Change the same pair separation by moving " + ", ".join(contrast["moving"])
                              + " while keeping " + ", ".join(contrast["fixed"]) + " stationary. "
                              + "Inspect the measured competing features in the realised scenes.")
            plan["rationale"] = r["rationale"]
        if cap["op"] == "add_obstacle":
            r.update(support=cap["support"], asset=cap["asset"], count=cap["count"], region=cap["region"],
                     purpose=plan["purpose"], placement_evidence=placement_evidence(cap, ledger))
            if cap["region"] == "observed_hand_samples":
                ref = scene.context["successful_reference"]
                r["placement_evidence"]["successful_reference"] = {k: ref[k] for k in ("run_id", "environment_id", "scene_version", "policy_version", "sha256", "channel")}
        chosen.append(r)
        if len(chosen) >= plan["maximum_factors"]:
            break
    if not chosen and plan.get("geometry_checks"):
        plan["limitations"].append("No proposed interval supplied two adjacent physically admissible samples; no variation scheduled.")
        plan["nominal_only"] = not ({"environment_infeasible", "invalid_environment"} & plan.get("baseline_outcomes", {}).keys())
    plan["hypotheses"] = [r["factor"] for r in chosen]
    if plan["purpose"] == "discriminate":
        plan["requested_contrast"] = dict(vary_one_of=plan["competing_features"],
                                          hold_others_approximately_fixed=True, probe_operations=plan["hypotheses"])
        if chosen and all(r["op"] == "add_obstacle" for r in chosen):
            plan["requested_contrast"].update(vary_one_of=["enrichment/reference_gap_m"],
                                             fixed_original_features=plan["competing_features"])
            plan["rationale"] = "Vary clearance to new clutter at the reference while preserving the original layout."
            plan["limitations"].append("This tests a related local obstruction hypothesis. It cannot isolate the original pairwise effect.")
            for r in chosen:
                r["rationale"] = plan["rationale"]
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

"""Simulator-independent sampling. Positions and footprints use XY metres."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()[:24]


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


@dataclass
class Scene:
    key: str
    task: str
    entities: dict
    capabilities: dict
    relationships: list
    context: dict


def check_recipe(scene, recipe):
    cap = scene.capabilities.get(recipe.get("factor"))
    if cap is None:
        raise ValueError("unknown or unsupported factor")
    lo, hi = recipe["range"]
    if not (number(lo) and number(hi) and cap["range"][0] <= lo < hi <= cap["range"][1]):
        raise ValueError("recipe exceeds capability bounds")
    if not isinstance(recipe.get("rationale"), str) or not recipe["rationale"].strip():
        raise ValueError("missing rationale")
    weight = recipe.get("weight", 1)
    if not number(weight) or weight <= 0:
        raise ValueError("invalid weight")
    return cap


def realise(scene, factor=None, value=None, *, placement_audit=None):
    if factor is not None and scene.capabilities[factor]["op"] == "add_obstacle":
        from adaptive.enrichment import place
        return place(scene, factor, value, placement_audit)
    entities = deepcopy(scene.entities)
    changes = []
    if factor is not None:
        cap = scene.capabilities[factor]
        entity = entities[cap["entity"]]
        if cap["op"] == "separation":
            for key, gains in cap["gains"].items():
                xy = [x + value*g for x,g in zip(entities[key]["xy"], gains, strict=True)]
                entities[key]["xy"] = xy
                changes.append(dict(entity=key, field="xy", value=xy))
            return entities, changes
        if cap["op"] == "translate":
            axis = cap["axis"]
            entity["xy"][axis] += value
            field, actual = "xy", entity["xy"]
        elif cap["op"] == "scale_property":
            field = cap["property"]
            actual = entity["properties"][field] * value
            entity["properties"][field] = actual
        else:
            raise ValueError("unsupported operation")
        changes.append(dict(entity=cap["entity"], field=field, value=actual))
    return entities, changes


def measure(entities):
    features = {}
    for key, entity in entities.items():
        for prop, value in entity.get("properties", {}).items():
            if number(value):
                features[f"property/{key}/{prop}"] = value
        for axis, value in enumerate(entity.get("size") or []):
            if number(value):
                features[f"size/{key}/{axis}"] = value
    positioned = [(key, e) for key, e in sorted(entities.items()) if e.get("xy") is not None]
    for i, (key, entity) in enumerate(positioned):
        for other, neighbour in positioned[:i]:
            features[f"distance/{other}/{key}"] = math.dist(entity["xy"], neighbour["xy"])
            if (entity.get("size") and neighbour.get("size")
                    and "support" not in (entity.get("role"), neighbour.get("role"))):
                gaps = [abs(x-y) - (w+h)/2 for x,y,w,h in
                        zip(entity["xy"], neighbour["xy"], entity["size"], neighbour["size"], strict=True)]
                features[f"footprint_gap/{other}/{key}"] = math.hypot(*(max(0, g) for g in gaps))
        support = entities.get(entity.get("support"))
        if support and support.get("shape") != "cylinder" and support.get("size") and support.get("xy") is not None and entity.get("size"):
            features[f"edge/{key}"] = min(
                (s - w) / 2 - abs(a - b) for s, w, a, b in
                zip(support["size"], entity["size"], support["xy"], entity["xy"], strict=True)
            )
        if (support and support.get("shape") == "cylinder" and entity.get("footprint") in {"disk", "registered_aabb"}
                and support.get("size") and entity.get("size") and support.get("xy") is not None
                and math.isclose(*support["size"], rel_tol=1e-9)):
            dx, dy = (abs(x-y) for x,y in zip(entity["xy"], support["xy"], strict=True))
            width, depth = entity["size"]
            outer_radius = (math.hypot(dx, dy) + width/2 if entity["footprint"] == "disk"
                            else math.hypot(dx + width/2, dy + depth/2))
            features[f"edge/{key}"] = support["size"][0]/2 - outer_radius
    return features


def sampled_interval(bounds, check, *, neutral=None):
    """Find a contiguous run of admissible samples. Final per-environment QA still applies."""
    lo, hi = bounds
    points = {lo, hi, *(lo + (hi-lo)*i/8 for i in range(1, 8))}
    if neutral is not None and lo <= neutral <= hi:
        points.add(neutral)
    runs, valid, errors = [], [], Counter()
    for value in sorted(points):
        try:
            check(value)
        except ValueError as exc:
            errors[str(exc)] += 1
            if valid:
                runs.append(valid)
                valid = []
        else:
            valid.append(value)
    if valid:
        runs.append(valid)
    intervals = [[r[0], r[-1]] for r in runs if len(r) >= 2]
    selected = max(intervals, key=lambda pair: pair[1]-pair[0], default=None)
    return selected, dict(requested=[lo, hi], tested=len(points), sampled_intervals=intervals,
                          rejected=dict(errors))


def initial_slots(scene, recipes, count):
    """Share non-control slots across recipes; each recipe receives disjoint strata."""
    slots = [i for i in range(count) if i % 10]
    plan = {}
    for offset, recipe in enumerate(recipes):
        assigned = slots[offset::len(recipes)]
        lo, hi = recipe["range"]
        for j, slot in enumerate(assigned):
            n = len(assigned)
            lower, upper = lo + (hi-lo)*j/n, lo + (hi-lo)*(j+1)/n
            if n == 1:
                neutral = 1 if scene.capabilities[recipe["factor"]]["op"] == "scale_property" else 0
                endpoint = max((lo, hi), key=lambda v: abs(v-neutral))
            elif j == 0:
                endpoint = lo
            elif j == n-1:
                endpoint = hi
            else:
                endpoint = None
            plan[slot] = recipe, (lower, upper), endpoint
    return plan


def baseline_value(scene, edit):
    entity = scene.entities[edit["entity"]]
    return entity["xy"] if edit["field"] == "xy" else entity["properties"][edit["field"]]


def generate_batch(scene, recipes, seed, count, validate, *, initial=False, experiment=None, seen=(), blocked=()):
    """validate(changes) checks the projected baseline and raises ValueError on rejection."""
    from adaptive.evidence import condition_key
    from adaptive.enrichment import PlacementRejected

    if count < 1 or (not recipes and experiment is None):
        raise ValueError("positive count and at least one supported recipe required")
    for recipe in recipes:
        check_recipe(scene, recipe)
    validate([])
    rng = random.Random(seed)
    rows, rejected = [], Counter()
    placement_audit = Counter()
    slots = initial_slots(scene, recipes, count) if (initial or experiment) and recipes else {}
    occupied, forbidden = set(seen), set(blocked)
    exhausted = []
    comparison = (experiment or {}).get("comparison")
    repeats = (experiment or {}).get("repeats", [])
    varied_index = 0
    missed_endpoints = []
    for index in range(count):
        # Keep a nominal control in the first slot of each group of ten.
        control = index % 10 == 0
        if experiment and not recipes and not (index == 0 and experiment.get("nominal_only")):
            break
        arm = varied_index % 2
        repeat = repeats[varied_index % len(repeats)] if repeats else None
        if not control:
            varied_index += 1
        weights = [r.get("weight", 1) for r in recipes]
        planned = slots.get(index)
        recipe = None
        if not control:
            recipe = planned[0] if planned else rng.choices(recipes, weights=weights)[0]
        band = recipe.get("focus") if recipe and rng.random() < 0.65 else None
        for attempt in range(120):
            if not experiment and attempt >= 80 and not control:
                # Fall back to valid exploration when the sampled band cannot be realised.
                recipe = rng.choices(recipes, weights=weights)[0]
                band = None
            factor = recipe["factor"] if recipe else None
            if repeat is not None and not control:
                value = repeat
            elif experiment and not initial and not control:
                value = rng.uniform(*recipe["range"])
            elif planned and attempt < 40:
                value = planned[2] if attempt == 0 and planned[2] is not None else rng.uniform(*planned[1])
            else:
                value = rng.uniform(*recipe["range"]) if recipe else None
            try:
                entities, changes = realise(scene, factor, value, placement_audit=placement_audit)
            except PlacementRejected as exc:
                rejected[str(exc)] += 1
                if initial and planned and attempt == 0 and planned[2] is not None:
                    missed_endpoints.append(dict(factor=factor, value=value, reason=str(exc)))
                continue
            features = measure(entities)
            if recipe:
                features["parameter"] = value
                if scene.capabilities[factor]["op"] == "add_obstacle":
                    anchor = scene.entities[scene.capabilities[factor]["entity"]]
                    gaps = []
                    for edit in changes:
                        box = edit["value"]
                        gaps.append(math.hypot(*(max(0, abs(x-y)-(a+b)/2) for x,y,a,b in
                                    zip(box["xy"], anchor["xy"], box["size"], anchor["size"], strict=True))))
                    features["enrichment/reference_gap_m"] = min(gaps)
            if comparison and not control:
                low, high = comparison["bands"][arm]
                if not low <= features.get(comparison["feature"], math.inf) <= high:
                    continue
            if experiment:
                key = condition_key(changes)
                if key in forbidden or (not control and repeat is None and key in occupied):
                    continue
                if not control and all(edit["field"] != "add_obstacle" and edit["value"] == baseline_value(scene, edit) for edit in changes):
                    continue
            if band and not band["low"] <= features.get(band["feature"], math.inf) <= band["high"]:
                continue
            try:
                validate(changes)
            except ValueError as exc:
                rejected[str(exc)] += 1
                if initial and planned and attempt == 0 and planned[2] is not None:
                    missed_endpoints.append(dict(factor=factor, value=value, reason=str(exc)))
                continue
            env_id = "env-" + digest([scene.key, changes, seed, index])
            rows.append(dict(environment_id=env_id, factor=factor, parameter=value, changes=changes,
                             features=features, scene_key=scene.key))
            if experiment:
                occupied.add(key)
                if comparison and not control:
                    rows[-1]["comparison_arm"] = arm
            break
        else:
            if experiment:
                exhausted.append(index)
                continue
            raise ValueError(f"could not generate valid instance {index}: {dict(rejected)}")
    return dict(seed=seed, scene_key=scene.key, recipes=deepcopy(recipes), environments=rows,
                rejections=dict(rejected), sampling="boundary_stratified" if initial else "procedural",
                rejected_endpoints=missed_endpoints, **({"unfilled_slots": exhausted} if experiment else {}),
                **({"placement_candidates": dict(placement_audit)} if placement_audit else {}))


def discover(batch, feedback):
    """Screen matched observations. Multiple co-moving features remain explicitly unresolved."""
    from adaptive.evidence import update_ledger

    policies = {(r.get("policy_version"), r.get("controller_mode")) for r in feedback
                if r.get("cohort", "adaptive_stress") == "adaptive_stress" and r["status"] == "completed"}
    if len(policies) > 1:
        raise ValueError("supply feedback for one policy version at a time")
    policy, mode = next(iter(policies), (None, None))
    scope = dict(scene_key=batch["scene_key"], task=batch.get("task"), policy_version=policy, controller_mode=mode)
    _, findings = update_ledger(batch, feedback, scope)
    return {key: result for key, result in findings.items() if result["conditions"] >= 6}


def adapt_recipes(scene, recipes, findings):
    """Compatibility entry point for callers without a persistent ledger."""
    adapted = deepcopy(recipes)
    for recipe in adapted:
        cap = check_recipe(scene, recipe)
        recipe.pop("focus", None)
        finding = findings.get(recipe["factor"], {})
        if "all_failed" in finding:
            neutral = 1 if cap["op"] == "scale_property" else 0
            lo, hi = recipe["range"]
            nearest = min(hi, max(lo, neutral))
            recipe["range"] = [(v + nearest) / 2 for v in (lo, hi)]
            recipe["weight"] = 0.5
        elif finding.get("status") == "confounded":
            recipe["experiment_purpose"] = "discriminate"
            recipe["competing_features"] = finding["competing_features"]
        elif finding.get("bracket"):
            recipe["range"] = list(finding["bracket"])
        check_recipe(scene, recipe)
    return adapted

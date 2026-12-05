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


def realise(scene, factor=None, value=None):
    entities = deepcopy(scene.entities)
    changes = []
    if factor is not None:
        cap = scene.capabilities[factor]
        entity = entities[cap["entity"]]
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
        support = entities.get(entity.get("support"))
        if support and support.get("shape") != "cylinder" and support.get("size") and support.get("xy") is not None and entity.get("size"):
            features[f"edge/{key}"] = min(
                (s - w) / 2 - abs(a - b) for s, w, a, b in
                zip(support["size"], entity["size"], support["xy"], entity["xy"], strict=True)
            )
    return features


def generate_batch(scene, recipes, seed, count, validate):
    """validate(changes) checks the projected baseline and raises ValueError on rejection."""
    if count < 1 or not recipes:
        raise ValueError("positive count and at least one supported recipe required")
    for recipe in recipes:
        check_recipe(scene, recipe)
    validate([])
    rng = random.Random(seed)
    rows, rejected = [], Counter()
    for index in range(count):
        # A trusted control every ten slots; targeted draws retain unconditional exploration.
        control = index % 10 == 0
        weights = [r.get("weight", 1) for r in recipes]
        recipe = None if control else rng.choices(recipes, weights=weights)[0]
        band = recipe.get("focus") if recipe and rng.random() < 0.65 else None
        for attempt in range(120):
            if attempt >= 80 and not control:
                # Fall back to valid exploration when the sampled band cannot be realised.
                recipe = rng.choices(recipes, weights=weights)[0]
                band = None
            factor = recipe["factor"] if recipe else None
            value = rng.uniform(*recipe["range"]) if recipe else None
            entities, changes = realise(scene, factor, value)
            features = measure(entities)
            if recipe:
                features["parameter"] = value
            if band and not band["low"] <= features.get(band["feature"], math.inf) <= band["high"]:
                continue
            try:
                validate(changes)
            except ValueError as exc:
                rejected[str(exc)] += 1
                continue
            env_id = "env-" + digest([scene.key, changes, seed, index])
            rows.append(dict(environment_id=env_id, factor=factor, parameter=value, changes=changes,
                             features=features, scene_key=scene.key))
            break
        else:
            raise ValueError(f"could not generate valid instance {index}: {dict(rejected)}")
    return dict(seed=seed, scene_key=scene.key, recipes=deepcopy(recipes), environments=rows,
                rejections=dict(rejected))


def discover(batch, feedback):
    """Contrast two halves of each observed feature within a factor, once per environment."""
    by_id = {row["environment_id"]: row for row in batch["environments"]}
    outcomes = {}
    policies = set()
    for result in feedback:
        key, success = result["environment_id"], result["success"]
        if result.get("cohort", "adaptive_stress") != "adaptive_stress" or result.get("feasibility") == "infeasible":
            continue
        if key not in by_id or result["status"] != "completed" or type(success) is not bool:
            continue
        policies.add((result.get("policy_version"), result.get("controller_mode")))
        outcomes.setdefault(key, set()).add(success)
    if len(policies) > 1:
        raise ValueError("supply feedback for one policy version at a time")
    findings = {}
    for recipe in batch["recipes"]:
        factor = recipe["factor"]
        obs = [(by_id[k]["features"], next(iter(v))) for k, v in outcomes.items()
               if len(v) == 1 and by_id[k]["factor"] == factor]
        if len(obs) < 6:
            continue
        if not any(success for _, success in obs):
            findings[factor] = {"all_failed": len(obs)}
            continue
        best_gap = 0.24
        for feature in sorted(set.intersection(*(set(f) for f, _ in obs))):
            ordered = sorted((f[feature], success) for f, success in obs)
            split = len(ordered) // 2
            left, right = ordered[:split], ordered[split:]
            if left[-1][0] == right[0][0]:
                continue
            rates = [sum(s for _, s in group) / len(group) for group in (left, right)]
            gap = abs(rates[0] - rates[1])
            if gap > best_gap:
                group = left if rates[0] < rates[1] else right
                findings[factor] = dict(feature=feature, low=group[0][0], high=group[-1][0],
                                        success_rates=rates, counts=[len(left), len(right)])
                best_gap = gap
    return findings


def adapt_recipes(scene, recipes, findings):
    adapted = deepcopy(recipes)
    for recipe in adapted:
        cap = check_recipe(scene, recipe)
        finding = findings.get(recipe["factor"])
        if not finding:
            continue
        recipe.pop("focus", None)
        if "all_failed" in finding:
            neutral = 0 if cap["op"] == "translate" else 1
            recipe["range"] = [(v + neutral) / 2 for v in recipe["range"]]
            recipe["weight"] = 0.5
        else:
            recipe["weight"] = 2
            recipe["focus"] = finding
        check_recipe(scene, recipe)
    return adapted

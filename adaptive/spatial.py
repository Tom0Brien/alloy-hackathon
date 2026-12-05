"""Compile a change in planar centre separation into permitted primitive translations."""

import math
from itertools import combinations


def separation_factors(entities, capabilities, *, endpoint_choices=False):
    axes = {}
    for cap in capabilities.values():
        if cap["op"] == "translate":
            axes.setdefault(cap["entity"], {})[cap["axis"]] = cap["range"]
    located = {k: e for k, e in entities.items() if isinstance(e.get("xy"), (list, tuple))
               and len(e["xy"]) == 2 and all(type(v) in (int, float) and math.isfinite(v) for v in e["xy"])
               and e.get("role") != "support"}
    factors = {}
    for a, b in combinations(sorted(located), 2):
        delta = [x-y for x,y in zip(located[a]["xy"], located[b]["xy"], strict=True)]
        distance = math.hypot(*delta)
        if distance == 0:
            continue
        direction = [v/distance for v in delta]
        movable = [k for k in (a,b) if all(v == 0 or i in axes.get(k, {}) for i,v in enumerate(direction))]
        if not movable:
            continue
        choices = [movable]
        if endpoint_choices and len(movable) == 2:
            choices.extend([key] for key in movable)
        for movers in choices:
            gains = {}
            low, high = -distance, math.inf
            for key in movers:
                sign = 1 if key == a else -1
                gains[key] = [sign*v/len(movers) for v in direction]
                for i, gain in enumerate(gains[key]):
                    if gain:
                        bounds = [x/gain for x in axes[key][i]]
                        low, high = max(low, min(bounds)), min(high, max(bounds))
            name = f"separation/{a}/{b}"
            if len(movers) < len(movable):
                name += "/move/" + movers[0]
            if low < high and name not in capabilities and name not in factors:
                factors[name] = dict(op="separation", entity=movers[0], pair=[a,b], gains=gains,
                                     baseline_distance_m=distance, range=[low, high])
    return factors

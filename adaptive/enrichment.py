"""Bounded placement of approved, static, axis-aligned boxes in a registered Z-up metre frame."""

import math
import random
from copy import deepcopy

from adaptive.core import digest, number


class PlacementRejected(ValueError):
    """A proposed placement failed a physical or operating-domain check."""


def vector(value, length, positive=False):
    return isinstance(value, (list, tuple)) and len(value) == length and all(
        number(v) and (not positive or v > 0) for v in value)


def domain_capabilities(scene, domain, geometry):
    allowed = {"source", "support", "assets", "max_count", "anchor_roles", "anchor_distance_m", "minimum_gap_m", "region_xy_m"}
    if not isinstance(domain, dict) or domain.keys() - allowed:
        raise ValueError("unsupported enrichment domain fields")
    source = domain.get("source")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("enrichment requires operating-domain provenance")
    count, bounds, gap = domain.get("max_count"), domain.get("anchor_distance_m"), domain.get("minimum_gap_m")
    if type(count) is not int or not 1 <= count <= 3:
        raise ValueError("authorise one to three static boxes per variation")
    if not vector(bounds, 2) or not 0 < bounds[0] < bounds[1] or not number(gap) or gap < 0:
        raise ValueError("invalid distance range or minimum clearance")
    roles = domain.get("anchor_roles")
    if not isinstance(roles, list) or not roles or not all(isinstance(r, str) and r for r in roles):
        raise ValueError("authorise semantic reference roles")
    region = domain.get("region_xy_m")
    if region is not None and (not vector(region, 4) or region[0] >= region[2] or region[1] >= region[3]):
        raise ValueError("invalid world-space insertion rectangle")
    assets = domain.get("assets")
    if not isinstance(assets, dict) or not assets:
        raise ValueError("empty approved box catalog")
    caps = {}
    for asset, spec in sorted(assets.items()):
        if (not asset or not isinstance(spec, dict) or set(spec) != {"size_m", "source"}
                or not vector(spec["size_m"], 3, True) or not isinstance(spec["source"], str) or not spec["source"].strip()):
            raise ValueError("an approved box needs positive XYZ dimensions and provenance")
        for anchor in sorted(geometry["anchors"]):
            if scene.entities[anchor].get("role") not in roles:
                continue
            for n in range(1, count + 1):
                key = f"add_obstacle/{asset}/{anchor}/{n}"
                caps[key] = dict(op="add_obstacle", entity=anchor, support=domain["support"], asset=asset,
                                 size_m=spec["size_m"], asset_source=spec["source"], count=n, range=list(bounds),
                                 parameter_units="centre distance from reference in metres",
                                 region="task_relative_proxy", minimum_gap_m=gap, region_xy_m=region)
    return caps


def add_reference_regions(scene, reference):
    scene.context["successful_reference"] = reference
    additions = {}
    for key, cap in scene.capabilities.items():
        if cap["op"] != "add_obstacle":
            continue
        x, y = scene.entities[cap["entity"]]["xy"]
        pad = math.hypot(*cap["size_m"][:2])/2
        top = scene.context["enrichment_geometry"]["top_z_m"] + cap["size_m"][2]
        if any(s[3] <= top and cap["range"][0]-pad <= math.hypot(s[1]-x,s[2]-y) <= cap["range"][1]+pad
               for s in reference["samples"]):
            additions[f"{key}/trace-{reference['sha256'][:16]}"] = dict(cap, region="observed_hand_samples",
                                                                       reference_sha256=reference["sha256"])
    scene.capabilities.update(additions)
    return len(additions)


def contains(lo, hi, xyz):
    return all(a <= v <= b for a,v,b in zip(lo,xyz,hi,strict=True))


def trace_hits(scene, entity):
    lo, hi = bounds_for(entity)
    return [s for s in scene.context["successful_reference"]["samples"] if contains(lo,hi,s[1:])]


def bounds_for(entity):
    x, y = entity["xy"]
    a, b = (v/2 for v in entity["size"])
    z = entity["base_z_m"]
    return [x-a, y-b, z], [x+a, y+b, z+entity["height_m"]]


def validate_box(entity, geometry, cap, occupied):
    lo, hi = bounds_for(entity)
    (sx, sy), (width, depth) = geometry["xy"], geometry["size"]
    dx = max(abs(lo[0]-sx), abs(hi[0]-sx)) / (width/2)
    dy = max(abs(lo[1]-sy), abs(hi[1]-sy)) / (depth/2)
    if max(dx, dy) > 1 or (geometry["shape"] == "cylinder" and dx*dx+dy*dy > 1):
        raise PlacementRejected("physical: full obstacle footprint exceeds support")
    region = cap["region_xy_m"]
    if region and (lo[0] < region[0] or lo[1] < region[1] or hi[0] > region[2] or hi[1] > region[3]):
        raise PlacementRejected("domain: obstacle extends outside the authorised region")
    for other_lo, other_hi in occupied:
        # Face contact with the supporting plane is intended. Other overlapping heights require XY separation.
        if hi[2] <= other_lo[2] + 1e-7 or lo[2] >= other_hi[2] - 1e-7:
            continue
        gaps = [max(other_lo[k] - hi[k], lo[k] - other_hi[k]) for k in (0, 1)]
        if max(gaps) < 0:
            raise PlacementRejected("physical: initial intersection")
        if math.hypot(*(max(v, 0) for v in gaps)) < cap["minimum_gap_m"]:
            raise PlacementRejected("domain: minimum initial clearance")
    return lo, hi


def place(scene, factor, distance, audit=None):
    cap = scene.capabilities[factor]
    geometry = scene.context["enrichment_geometry"]
    if not number(distance) or not cap["range"][0] <= distance <= cap["range"][1]:
        raise PlacementRejected("domain: reference distance outside permitted range")
    anchor = scene.entities[cap["entity"]]["xy"]
    rng = random.Random(digest([scene.key, factor, distance]))
    occupied = list(geometry["occupied"])
    trace = scene.context.get("successful_reference") if cap["region"] == "observed_hand_samples" else None
    angles = []
    if trace is not None:
        pad = math.hypot(*cap["size_m"][:2])/2
        top = geometry["top_z_m"] + cap["size_m"][2]
        for _, x, y, z in trace["samples"]:
            dx, dy = x-anchor[0], y-anchor[1]
            if z <= top and abs(math.hypot(dx,dy)-distance) <= pad:
                angles.append(math.atan2(dy,dx))
        if not angles:
            raise PlacementRejected("evidence: no measured hand sample at requested radius and height")
    entities, changes = deepcopy(scene.entities), []
    for slot in range(cap["count"]):
        key = "enrich_" + digest([scene.key, cap["support"], cap["asset"], slot])[:16]
        if key in entities or key in geometry["reserved_names"]:
            raise PlacementRejected("domain: generated identity already in use")
        entity = dict(role="distractor", shape="box", size=cap["size_m"][:2], height_m=cap["size_m"][2],
                      base_z_m=geometry["top_z_m"], support=cap["support"], motion="static", yaw_rad=0,
                      asset=cap["asset"], source=cap["asset_source"])
        for _ in range(48):
            angle = rng.uniform(-math.pi, math.pi)
            if angles:
                half_angle = math.atan2(min(cap["size_m"][:2])/2, distance)
                angle = rng.choice(angles) + rng.uniform(-half_angle, half_angle)
            entity["xy"] = [anchor[0]+distance*math.cos(angle), anchor[1]+distance*math.sin(angle)]
            try:
                bbox = validate_box(entity, geometry, cap, occupied)
                reference = scene.context.get("successful_reference")
                if reference and contains(*bbox, reference["initial_hand"]):
                    raise PlacementRejected("physical: measured initial hand position inside box")
                if trace is not None and not trace_hits(scene, entity):
                    raise PlacementRejected("evidence: require a measured hand sample inside the box")
            except PlacementRejected as exc:
                reason = str(exc)
                if audit is not None:
                    audit[reason] += 1
                continue
            if audit is not None:
                audit["accepted box"] += 1
            occupied.append(bbox)
            entities[key] = entity
            changes.append(dict(entity=key, field="add_obstacle", factor=factor, value=entity))
            break
        else:
            raise PlacementRejected(f"bounded placement exhausted for box {slot+1}: {reason}")
    return entities, changes

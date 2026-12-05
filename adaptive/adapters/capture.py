"""Capture detector JSON (centimetres) and shared measured-planar-bounds projection."""

import math
from copy import deepcopy

from adaptive.adapters.scene import SceneAdapter
from adaptive.core import digest, number


def layout(desk, parts, key, task):
    """A single translation preserves all baseline part-part relationships."""
    if not parts:
        raise ValueError("capture contains no editable object geometry")
    ranges = []
    for axis in range(2):
        lower = min(p["xy"][axis] - p["size"][axis] / 2 for p in parts.values())
        upper = max(p["xy"][axis] + p["size"][axis] / 2 for p in parts.values())
        ranges.append((lower, upper))
    assembly = dict(role="obstacle assembly", xy=[(lo+hi)/2 for lo, hi in ranges],
                    size=[hi-lo for lo, hi in ranges], support="Desktop")
    caps = {}
    for axis, label in enumerate("xy"):
        half = desk["size"][axis] / 2
        center = desk["xy"][axis]
        lower, upper = ranges[axis]
        caps[f"{key}.{label}"] = dict(entity=key, op="translate", axis=axis,
                                      range=[center-half-lower, center+half-upper])
    return dict(task=task or "", entities={"Desktop": desk, key: assembly}, capabilities=caps,
                relationships=[[key, "supported_by", "Desktop"]],
                context={"captured_parts": parts, "validation_scope": "XY containment; mutual part poses preserved"})


class DetectionAdapter(SceneAdapter):
    def __init__(self, raw, task=None):
        self.document = deepcopy(raw)
        width, depth = raw.get("desk_width_cm"), raw.get("desk_depth_cm")
        if not all(number(x) and x > 0 for x in (width, depth)):
            raise ValueError("detector input requires positive desk dimensions in centimetres")
        desk = dict(role="support", xy=[width/200, depth/200], size=[width/100, depth/100])
        parts = {}
        for i, obj in enumerate(raw.get("objects", [])):
            shape = obj.get("shape")
            if shape not in {"box", "cylinder"} or not all(number(obj.get(k)) for k in
                    ("width", "depth", "height", "x", "y", "z", "yaw", "tilt")):
                raise ValueError(f"unsupported or incomplete detected primitive {i}")
            w, d, h = [obj[k] / 100 for k in ("width", "depth", "height")]
            if min(w,d,h) <= 0:
                raise ValueError("detected primitive dimensions must be positive")
            # World AABB of the primitive's local bounding box after X tilt and Z yaw.
            yaw, tilt = map(math.radians, (obj["yaw"],obj["tilt"]))
            d_rot = abs(math.cos(tilt))*d + abs(math.sin(tilt))*h
            c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
            parts[str(i)] = dict(name=obj.get("name"), shape=shape, xy=[obj["x"]/100, obj["y"]/100],
                                 size=[c*w+s*d_rot, s*w+c*d_rot], z=obj["z"]/100)
        model = layout(desk, parts, "assembly", task or raw.get("task"))
        model["constraints"] = raw.get("constraints")
        super().__init__(model)
        self.scene.key = digest([self.scene.key, raw])

    def project(self, changes):
        raw = deepcopy(self.document)
        for change in changes:
            dx,dy = [a-b for a,b in zip(change["value"], self.scene.entities["assembly"]["xy"], strict=True)]
            for obj in raw["objects"]:
                obj["x"] += dx*100
                obj["y"] += dy*100
        return raw

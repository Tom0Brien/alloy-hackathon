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


class CaptureLayoutAdapter(SceneAdapter):
    def validate(self, changes):
        super().validate(changes)
        desk = self.scene.entities["Desktop"]
        if desk.get("shape") != "cylinder":
            return
        base = self.scene.entities[self.assembly]["xy"]
        final = changes[-1]["value"] if changes else base
        for part in self.scene.context["captured_parts"].values():
            # The farthest projected box corner must lie inside the desktop ellipse.
            distance = 0
            for axis in (0, 1):
                offset = part["xy"][axis] + final[axis] - base[axis] - desk["xy"][axis]
                far_edge = abs(offset) + part["size"][axis] / 2
                distance += (2 * far_edge / desk["size"][axis]) ** 2
            if distance > 1 + 1e-12:
                raise ValueError("part extends beyond elliptical desktop")


class DetectionAdapter(CaptureLayoutAdapter):
    def __init__(self, raw, task=None):
        self.document = deepcopy(raw)
        width, depth = raw.get("desk_width_cm"), raw.get("desk_depth_cm")
        if not all(number(x) and x > 0 for x in (width, depth)):
            raise ValueError("detector input requires positive desk dimensions in centimetres")
        desktop_shape = raw.get("desktop_shape", "box")
        if desktop_shape not in {"box", "cylinder"}:
            raise ValueError("unsupported desktop shape")
        desk = dict(role="support", shape=desktop_shape, xy=[width/200, depth/200], size=[width/100, depth/100])
        parts = {}
        self.assembly = "assembly"
        self.movable = []
        links = raw.get("attachments", [])
        parents = {link["child"]: link["parent"] for link in links}
        def attached_to_desktop(name):
            seen = set()
            while name in parents:
                if name in seen:
                    raise ValueError("cyclic capture attachment")
                seen.add(name)
                name = parents[name]
            return name == "Desktop"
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
            top = obj["z"]/100 + (abs(math.sin(tilt))*d + abs(math.cos(tilt))*h)/2
            if attached_to_desktop(obj.get("name")) or (top <= 1e-9 and obj["z"] < 0):
                continue
            self.movable.append(i)
            d_rot = abs(math.cos(tilt))*d + abs(math.sin(tilt))*h
            c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
            parts[str(i)] = dict(name=obj.get("name"), shape=shape, xy=[obj["x"]/100, obj["y"]/100],
                                 size=[c*w+s*d_rot, s*w+c*d_rot], z=obj["z"]/100)
        model = layout(desk, parts, "assembly", task or raw.get("task"))
        model["constraints"] = raw.get("constraints")
        model["context"]["attachments"] = links
        super().__init__(model)
        self.scene.key = digest([self.scene.key, raw])

    def project(self, changes):
        raw = deepcopy(self.document)
        for change in changes:
            dx,dy = [a-b for a,b in zip(change["value"], self.scene.entities["assembly"]["xy"], strict=True)]
            for index in self.movable:
                obj = raw["objects"][index]
                obj["x"] += dx*100
                obj["y"] += dy*100
                if "hinge" in obj:
                    obj["hinge"][0] += dx*100
                    obj["hinge"][1] += dy*100
        return raw

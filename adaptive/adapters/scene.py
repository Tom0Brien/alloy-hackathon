"""Normalise and project scene documents. Only this adapter knows the desk spec."""

import json
import runpy
import tempfile
import sys
from importlib import import_module
from copy import deepcopy
from pathlib import Path

from adaptive.core import Scene, digest, number


def team_reader(path):
    """Use a trusted checkout of the team's current, stdlib-only pipeline/spec.py."""
    load = runpy.run_path(str(path))["load_spec"]

    def read(data):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scene.json"
            path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
            return load(path)
    return read


def team_view(raw, reader):
    if reader is None:
        raise ValueError("SceneSpec input requires the teammate's current pipeline/spec.py")
    spec = reader(raw)
    mount_xy = spec.mount.position if spec.mount is not None else spec.robot.start[:2]
    entities = {"support": dict(role="support", xy=[0, 0], size=list(spec.desk.size)),
                "mount": dict(role="robot_base", xy=list(mount_xy)),
                "goal": dict(role="goal", xy=list(spec.bin.center),
                             surface=getattr(spec.bin, "surface", "desk"))}
    caps, paths = {}, {}
    for i, can in enumerate(spec.cans):
        key = f"target-{i}"
        entities[key] = dict(role="target", xy=list(can.position), support="support",
                             size=[2 * can.radius] * 2, properties={"mass": can.mass, "height": can.height})
        paths[key, "xy"] = ("cans", i, "position")
        paths[key, "mass"] = ("cans", i, "mass")
        for axis, name in enumerate("xy"):
            caps[f"{key}.{name}"] = dict(entity=key, op="translate", axis=axis, range=[-0.05, 0.05])
        mass_scale = raw["cans"][i].get("editable_mass_scale")
        if mass_scale is not None:
            caps[f"{key}.mass"] = dict(entity=key, op="scale_property", property="mass", range=mass_scale)
    return entities, caps, paths


class SceneAdapter:
    suffix = ".json"

    def __init__(self, raw, *, reader=None, task=None):
        self.raw = deepcopy(raw)
        self.team = "entities" not in raw and all(k in raw for k in ("desk", "cans", "bin"))
        self.reader = reader
        if self.team:
            entities, caps, self.paths = team_view(raw, reader)
        else:
            entities = deepcopy(raw.get("entities", {}))
            caps = deepcopy(raw.get("capabilities", {}))
            self.paths = {}
        self.unsupported = {}
        allowed = {}
        for key, cap in caps.items():
            reason = self.capability_issue(cap, entities)
            if reason:
                self.unsupported[key] = reason
            else:
                allowed[key] = cap
        objective = task or raw.get("task") or raw.get("description", "")
        self.scene = Scene(digest([raw, objective, entities, allowed]), objective, entities, allowed,
                           raw.get("relationships", []), raw.get("context", {}))

    def capability_issue(self, cap, entities):
        if not isinstance(cap, dict) or cap.get("constraints"):
            return "unsupported capability or constraint"
        entity = entities.get(cap.get("entity"))
        bounds = cap.get("range", [])
        if (entity is None or not isinstance(bounds, (tuple, list)) or len(bounds) != 2
                or not all(map(number, bounds)) or bounds[0] >= bounds[1]):
            return "missing entity or finite ordered bounds"
        if cap.get("op") == "translate":
            if type(cap.get("axis")) is not int or cap["axis"] not in (0, 1) or not bounds[0] <= 0 <= bounds[1]:
                return "requires XY axis and range around baseline"
            if not pair(entity.get("xy")) or not pair(entity.get("size"), positive=True):
                return "missing baseline position or footprint"
            if not self.team:
                support = entities.get(entity.get("support"), {})
                if not pair(support.get("xy")) or not pair(support.get("size"), positive=True):
                    return "missing support geometry"
                for peer in entities.values():
                    if peer.get("support") == entity["support"] and (
                        not pair(peer.get("xy")) or not pair(peer.get("size"), positive=True)
                    ):
                        return "missing shared-support occupancy geometry"
        elif cap.get("op") == "scale_property":
            value = entity.get("properties", {}).get(cap.get("property"))
            if not number(value) or value <= 0 or not 0 < bounds[0] <= 1 <= bounds[1]:
                return "requires positive baseline property and authorised scale around one"
        else:
            return "unsupported operation"

    def project(self, changes):
        raw = deepcopy(self.raw)
        for edit in changes:
            key, field, value = edit["entity"], edit["field"], deepcopy(edit["value"])
            if self.team:
                path = self.paths[key, field]
                raw[path[0]][path[1]][path[2]] = value
            elif field == "xy":
                raw["entities"][key]["xy"] = value
            else:
                raw["entities"][key]["properties"][field] = value
        return raw

    def write(self, changes, path):
        path.write_text(json.dumps(self.project(changes), indent=2, allow_nan=False), encoding="utf-8")

    def validate(self, changes):
        # Validate the adapter's geometry model, including when the output has different units.
        raw = SceneAdapter.project(self, changes)
        if raw.get("constraints") or any(e.get("constraints") for e in self.scene.entities.values()):
            raise ValueError("explicit constraints require an adapter that implements them")
        if self.team:
            self.reader(raw)
            return
        # The semantic adapter models axis-aligned footprints on a declared support.
        occupants = [(k, e) for k, e in raw.get("entities", {}).items() if "support" in e]
        for i, (key, entity) in enumerate(occupants):
            support = raw["entities"].get(entity["support"], {})
            if any(not pair(e.get("xy")) or not pair(e.get("size"), positive=True) for e in (support, entity)):
                raise ValueError(f"unknown placement geometry for {key}")
            if any(abs(x - y) + w / 2 > s / 2 for x, y, w, s in
                   zip(entity["xy"], support["xy"], entity["size"], support["size"], strict=True)):
                raise ValueError(f"{key} outside support")
            for other, peer in occupants[:i]:
                if peer["support"] == entity["support"] and all(abs(x - y) < (a + b) / 2 for x, y, a, b in
                        zip(entity["xy"], peer["xy"], entity["size"], peer["size"], strict=True)):
                    raise ValueError(f"{key} overlaps {other}")


def pair(value, positive=False):
    return isinstance(value, (list, tuple)) and len(value) == 2 and all(
        number(n) and (not positive or n > 0) for n in value)


def team_usda_writer(spec_path, adapter):
    """Use the same builder and byte hash as downstream. Import only for USDA exports."""
    root = Path(spec_path).resolve().parents[1]
    sys.path.insert(0, str(root))
    try:
        builder = import_module("pipeline.build_scene")
        runner = import_module("pipeline.__main__")
    finally:
        sys.path.pop(0)
    if Path(builder.__file__).resolve().parents[1] != root:
        raise ValueError("a different pipeline checkout is already imported")

    def write(changes, path):
        spec = adapter.reader(adapter.project(changes))
        stage = builder.build_stage(spec)
        path.write_text(stage.GetRootLayer().ExportToString())
        return dict(scene_asset=f"{runner.ASSET_PREFIX}/{spec.name}", scene_version=builder.scene_version(path))
    return write


def export_batch(adapter, batch, destination, usda_writer=None):
    """Publish the full batch together so a failed conversion can be retried."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "batch"
        stage.mkdir()
        manifest = deepcopy(batch)
        for row in manifest["environments"]:
            path = stage / (row["environment_id"] + adapter.suffix)
            adapter.write(row["changes"], path)
            if usda_writer:
                row.update(usda_writer(row["changes"], path.with_suffix(".usda")))
        (stage / "batch.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        stage.rename(destination)

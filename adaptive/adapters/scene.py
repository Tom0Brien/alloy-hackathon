"""Normalise and project scene documents. Only this adapter knows the desk spec."""

import json
import math
import hashlib
import runpy
import tempfile
import sys
from importlib import import_module
from copy import deepcopy
from pathlib import Path

from adaptive.core import Scene, digest, number
from adaptive.spatial import separation_factors
from adaptive.adapters.enrichment import check_edits, verify_block
from adaptive.enrichment import bounds_for
from adaptive.adapters.calibration import calibrated_input, finish_ingest
from adaptive.adapters import mobility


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
    for group in ("clutter", "obstacles"):
        for i, block in enumerate(getattr(spec, group, ())):
            entities[f"{group}-{i}"] = dict(role=group, name=block.name,
                xy=[(a+b)/2 for a,b in zip(block.min[:2], block.max[:2])],
                size=[b-a for a,b in zip(block.min[:2], block.max[:2])])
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
        self.scene.capabilities.update(separation_factors(entities, allowed, endpoint_choices=not self.team))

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
        check_edits(self.scene, changes)
        raw = deepcopy(self.raw)
        for edit in changes:
            key, field, value = edit["entity"], edit["field"], deepcopy(edit["value"])
            if field == "add_obstacle":
                if self.team:
                    lo, hi = bounds_for(value)
                    raw.setdefault("clutter", []).append(dict(name=key, min=lo, max=hi))
                else:
                    raw["entities"][key] = value
            elif field == "xy" and key in getattr(self, "mobility", {}):
                mobility.project(self, raw, key, value)
            elif self.team:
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
            try:
                spec = self.reader(raw)
            except ValueError as exc:
                if changes and "enrichment_domain" in self.scene.context:
                    raise ValueError(f"simulator compatibility: {exc}") from exc
                raise
            if getattr(self, "mobility", None) and any(edit["field"] == "xy" for edit in changes):
                capture_stage(self, spec)
            if getattr(self, "round_support", False):
                # The owner's SceneSpec checks the bounding rectangle of the capture.
                rx, ry = (v / 2 for v in spec.desk.size)
                footprints = []
                for can in spec.cans:
                    if math.isclose(rx, ry, abs_tol=1e-9):
                        if math.hypot(*can.position) + can.radius > rx + 1e-9:
                            raise ValueError("target footprint exceeds circular support")
                    else:
                        footprints.append((can.position, (can.radius, can.radius)))
                if spec.bin.surface == "desk":
                    center, half = self.goal_footprint
                    footprints.append((center, half))
                    for can in spec.cans:
                        dx, dy = (max(abs(x-y) - h, 0) for x, y, h in zip(can.position, center, half))
                        if math.hypot(dx, dy) < can.radius:
                            raise ValueError("target overlaps generated bin footprint")
                for (x, y), (a, b) in footprints:
                    if ((abs(x) + a) / rx)**2 + ((abs(y) + b) / ry)**2 > 1:
                        raise ValueError("target or goal footprint exceeds elliptical support")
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


def capture_stage(adapter, spec):
    """Apply realised transforms in the registered frame to a private copy of the captured USD."""
    from pxr import Gf, Sdf, Usd
    layer = Sdf.Layer.CreateAnonymous(".usda")
    layer.TransferContent(adapter.capture_layer)
    stage = Usd.Stage.Open(layer)
    stage.GetDefaultPrim().SetCustomDataByKey("task:spec_name", spec.name)
    for i, prim_path in enumerate(adapter.target_paths):
        target = stage.GetPrimAtPath(prim_path)
        translate = target.GetAttribute("xformOp:translate")
        original = adapter.raw["cans"][i]
        if list(spec.cans[i].position) != original["position"]:
            translate.Set(Gf.Vec3d(*spec.cans[i].position, translate.Get()[2]))
        if spec.cans[i].mass != original["mass"]:
            target.GetAttribute("physics:mass").Set(spec.cans[i].mass)
    if getattr(adapter, "mobility", None):
        moved_target = any(list(can.position) != original["position"] for can, original in
                           zip(spec.cans, adapter.raw["cans"], strict=True))
        mobility.apply(adapter, stage, spec, check_all=moved_target)
    return stage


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

    def write(raw, path):
        spec = adapter.reader(raw)
        new_blocks = spec.clutter[len(adapter.raw.get("clutter", [])):]
        if hasattr(adapter, "capture_layer"):
            stage = capture_stage(adapter, spec)
            if new_blocks:
                from dataclasses import replace
                builder.add_blocks(stage, replace(spec, clutter=new_blocks, obstacles=()))
        else:
            stage = builder.build_stage(spec)
        for block in new_blocks:
            verify_block(stage, block)
        path.write_bytes(stage.GetRootLayer().ExportToString().encode("utf-8"))
        return dict(scene_asset=f"{runner.ASSET_PREFIX}/{spec.name}", scene_version=builder.scene_version(path))
    return write


def ingest_adapter(capture, sidecar, spec_path, task, robot=None):
    """Keep the teammate's flattened capture as the source of geometry for every trial."""
    from pxr import Sdf, Usd, UsdGeom, UsdUtils
    capture = Path(capture).resolve()
    source = Usd.Stage.Open(str(capture))
    _, _, missing = UsdUtils.ComputeAllDependencies(str(capture))
    if missing:
        raise ValueError(f"missing capture asset dependencies: {list(missing)}")
    sys.path.insert(0, str(Path(spec_path).resolve().parents[1]))
    try:
        from pipeline import ingest
        if Path(ingest.__file__).resolve().parents[1] != Path(spec_path).resolve().parents[1]:
            raise ValueError("a different pipeline checkout is already imported")
        metadata = Path(sidecar) if sidecar else capture.with_suffix(".ingest.json")
        side = {}
        if sidecar or metadata.exists():
            side = json.loads(metadata.read_text(encoding="utf-8-sig"))
            name = side.get("name")
            if name is not None and (not isinstance(name, str) or not name or Path(name).name != name
                                     or name in {".", ".."} or ":" in name):
                raise ValueError("sidecar name must be a local scene name")
        with tempfile.TemporaryDirectory() as tmp:
            prepared = calibrated_input(capture, tmp, side, source)
            result = ingest.ingest_capture(prepared, sidecar=metadata if metadata.exists() else None, out_dir=tmp, robot=robot)
            report = json.loads(result.report_path.read_text())
            layer = Sdf.Layer.CreateAnonymous(".usda")
            layer.TransferContent(Sdf.Layer.FindOrOpen(str(result.usd_path)))
            stage = Usd.Stage.Open(layer)
            finish_ingest(stage, report, side, source)
            adapter = SceneAdapter(report["spec"], reader=team_reader(spec_path), task=task)
            adapter.capture_layer = layer
    finally:
        sys.path.pop(0)
    stage = Usd.Stage.Open(adapter.capture_layer)
    targets = sorted((p.GetCustomDataByKey("task:index"), str(p.GetPath())) for p in stage.Traverse()
                     if p.GetCustomDataByKey("task:role") == "target")
    if [i for i, _ in targets] != list(range(len(report["spec"]["cans"]))):
        raise ValueError("capture target indices disagree with derived spec")
    adapter.target_paths = [path for _, path in targets]
    bound_targets = [Sdf.Path(can["from"]) for can in report["cans"] if can["from"] != "sidecar"]
    for prim in source.Traverse():
        attachment = prim.GetRelationship("capture:attachedTo")
        if attachment and attachment.GetTargets():
            endpoints = [prim.GetPath(), *attachment.GetTargets()]
            if any(p.HasPrefix(t) or t.HasPrefix(p) for p in endpoints for t in bound_targets):
                raise ValueError(f"attached target at {prim.GetPath()}: downstream cylinder replacement would break its joint")
    for obj in report["objects"]:
        prim = source.GetPrimAtPath(obj["path"])
        obj["prim_type"] = prim.GetTypeName()
        if obj["role"] == "support":
            adapter.round_support = prim.IsA(UsdGeom.Cylinder)
            if adapter.round_support:
                adapter.scene.entities["support"]["shape"] = "cylinder"
        attachment = prim.GetRelationship("capture:attachedTo")
        if attachment:
            obj["attached_to"] = [str(path) for path in attachment.GetTargets()]
            obj["joint"] = prim.GetAttribute("capture:joint").Get()
    for i, target in enumerate(report["cans"]):
        adapter.scene.entities[f"target-{i}"]["source"] = target["from"]
    adapter.scene.context.update(capture_metadata=report["capture_metadata"], warnings=report["warnings"],
                                 robot=report["spec"].get("robot"), scenario=report["scenario"],
                                 objects=report["objects"], frame=report["frame"], scale_check=report["scale_check"],
                                 target_physics="Evaluation cylinders. Mass may be a simulator default.")
    adapter.scene.key = digest([adapter.scene.key, adapter.capture_layer.ExportToString()])
    adapter.capture_report = {k:report[k] for k in ("scenario", "frame", "scale_check", "warnings", "objects", "cans", "capture_metadata")}
    if side.get("adaptive"):
        adapter.capture_report["calibration"] = adapter.scene.context["calibration"] = side["adaptive"]
    adapter.capture_report["inputs"] = {}
    for key, file in (("scene", capture), ("sidecar", report["sidecar"])):
        if file:
            path = Path(file)
            adapter.capture_report["inputs"][key] = dict(name=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if adapter.round_support:
        if report["spec"]["bin"].get("surface", "desk") == "desk":
            goal, = (p for p in stage.Traverse() if p.GetCustomDataByKey("task:role") == "goal")
            bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"]).ComputeWorldBound(goal).ComputeAlignedRange()
            center, half = list(bounds.GetMidpoint())[:2], [v / 2 for v in list(bounds.GetSize())[:2]]
            adapter.goal_footprint = center, half
            if any(block.rect_gap(center, half) < 0 for block in adapter.reader(adapter.raw).clutter):
                raise ValueError("generated bin including rim overlaps protected clutter")
        adapter.validate([])
    if "movable_clutter" in side.get("adaptive", {}):
        mobility.configure(adapter, source, stage, side["adaptive"]["movable_clutter"], spec_path)
    return adapter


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
            if usda_writer:
                raw = adapter.project(row["changes"])
                # This is a generated asset identity. Even identical control geometry gets its own binding.
                raw["name"] = row["environment_id"]
                path.write_text(json.dumps(raw, indent=2, allow_nan=False), encoding="utf-8")
                row.update(usda_writer(raw, path.with_suffix(".usda")))
                moved = []
                for edit in row["changes"]:
                    unit = getattr(adapter, "mobility", {}).get(edit["entity"])
                    if unit and edit["field"] == "xy":
                        for index, prim in unit["members"].items():
                            block = raw["clutter"][index]
                            moved.append(dict(name=block["name"] + "@" + prim.rsplit("/", 1)[-1],
                                              prim=prim, min=block["min"], max=block["max"]))
                if moved:
                    row["relocated_clutter"] = moved
            else:
                adapter.write(row["changes"], path)
        (stage / "batch.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        stage.rename(destination)

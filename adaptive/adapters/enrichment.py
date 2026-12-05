"""Read placement geometry and bridge approved static entities to the team's block contract."""

import math
import sys
from importlib import import_module
from pathlib import Path

from adaptive.core import digest, number
from adaptive.enrichment import bounds_for, contains, domain_capabilities, trace_hits, validate_box, vector


def verify_block(stage, block):
    from pxr import Usd, UsdGeom, UsdPhysics
    matches = [p for p in stage.Traverse() if p.GetCustomDataByKey("task:role") == "clutter"
               and p.GetCustomDataByKey("task:name") == block.name]
    if len(matches) != 1:
        raise ValueError(f"simulator compatibility: missing or ambiguous inserted clutter {block.name}")
    obj = matches[0]
    image = UsdGeom.Imageable(obj)
    if (not obj.IsA(UsdGeom.Cube) or not obj.HasAPI(UsdPhysics.CollisionAPI)
            or not UsdPhysics.CollisionAPI(obj).GetCollisionEnabledAttr().Get()
            or image.ComputeVisibility() == UsdGeom.Tokens.invisible
            or image.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)):
        raise ValueError(f"simulator compatibility: inserted box {block.name} needs a visible cube with an enabled collider")
    parent = obj
    while parent and not parent.IsPseudoRoot():
        if parent.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f"simulator compatibility: inserted box {block.name} is dynamic")
        parent = parent.GetParent()
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(obj).ComputeAlignedRange()
    if math.dist(block.min, bbox.GetMin()) > 1e-6 or math.dist(block.max, bbox.GetMax()) > 1e-6:
        raise ValueError(f"simulator compatibility: inserted box {block.name} has incorrect registered bounds")


def stage_geometry(adapter, spec_path):
    from pxr import Usd, UsdGeom, UsdPhysics
    if hasattr(adapter, "capture_layer"):
        stage = Usd.Stage.Open(adapter.capture_layer)
    else:
        root = Path(spec_path).resolve().parents[1]
        sys.path.insert(0, str(root))
        try:
            builder = import_module("pipeline.build_scene")
            if Path(builder.__file__).resolve().parents[1] != root:
                raise ValueError("different team builder already loaded")
            stage = builder.build_stage(adapter.reader(adapter.raw))
        finally:
            sys.path.pop(0)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    if UsdGeom.GetStageUpAxis(stage) != "Z" or UsdGeom.GetStageMetersPerUnit(stage) != 1:
        raise ValueError("insertion requires registered Z-up metre coordinates")
    supports = [p for p in stage.Traverse() if p.GetCustomDataByKey("task:role") == "support"]
    if len(supports) != 1:
        raise ValueError("insertion requires a single known support")
    top = supports[0]
    if top.IsA(UsdGeom.Xform) and top.GetChild("Top"):
        top = top.GetChild("Top")
    if not (top.IsA(UsdGeom.Cube) or top.IsA(UsdGeom.Cylinder)) or not top.HasAPI(UsdPhysics.CollisionAPI):
        raise ValueError("insertion requires a known solid support primitive with collision")
    xf = UsdGeom.XformCache().GetLocalToWorldTransform(top)
    if any(abs(xf[i][j]) > 1e-7 for i in range(3) for j in range(3) if i != j):
        raise ValueError("rotated support frames are unsupported for insertion")
    cylinder = top.IsA(UsdGeom.Cylinder)
    if cylinder and UsdGeom.Cylinder(top).GetAxisAttr().Get() != "Z":
        raise ValueError("support cylinder must be upright")
    bbox = cache.ComputeWorldBound(top).ComputeAlignedRange()
    occupied, names = [], set()
    for p in stage.Traverse():
        names.update((str(p.GetName()), p.GetCustomDataByKey("task:name")))
        if p != top and p.IsA(UsdGeom.Boundable):
            box = cache.ComputeWorldBound(p).ComputeAlignedRange()
            if box.IsEmpty():
                raise ValueError(f"missing occupancy extent at {p.GetPath()}")
            occupied.append([list(box.GetMin()), list(box.GetMax())])
    # Reserve the task volume, including the empty interior of the bin.
    for p in stage.Traverse():
        if p.GetCustomDataByKey("task:role") == "goal":
            box = cache.ComputeWorldBound(p).ComputeAlignedRange()
            occupied.append([list(box.GetMin()), list(box.GetMax())])
    anchors = [k for k, e in adapter.scene.entities.items() if e.get("role") in {"target", "clutter"}]
    return dict(xy=list(bbox.GetMidpoint())[:2], size=list(bbox.GetSize())[:2], top_z_m=bbox.GetMax()[2],
                shape="cylinder" if cylinder else "box", occupied=occupied, anchors=anchors,
                reserved_names=sorted(n for n in names if n))


def semantic_geometry(scene, support_id):
    support = scene.entities[support_id]
    if (not vector(support.get("xy"), 2) or not vector(support.get("size"), 2, True)
            or support.get("shape") not in {"box", "cylinder"} or not number(support.get("top_z_m"))
            or support.get("yaw_rad", 0) != 0):
        raise ValueError("semantic insertion requires a level axis-aligned support footprint and top_z_m")
    occupied, anchors = [], []
    for key, e in scene.entities.items():
        if key == support_id:
            continue
        if not vector(e.get("xy"), 2) or not vector(e.get("size"), 2, True) or not number(e.get("height_m")) or e["height_m"] <= 0:
            raise ValueError(f"missing semantic occupancy bounds for {key}")
        base = e.get("base_z_m", support["top_z_m"] if e.get("support") == support_id else None)
        if not number(base) or e.get("yaw_rad", 0) != 0:
            raise ValueError(f"missing axis-aligned registered occupancy for {key}")
        occupied.append(bounds_for(dict(e, base_z_m=base)))
        if e.get("support") == support_id:
            anchors.append(key)
    return dict(xy=support["xy"], size=support["size"], shape=support["shape"], top_z_m=support["top_z_m"],
                occupied=occupied, anchors=anchors, reserved_names=sorted(scene.entities))


def configure(adapter, domain, spec_path=None):
    from adaptive.adapters.scene import SceneAdapter
    scene = adapter.scene
    if not isinstance(domain, dict) or not isinstance(domain.get("support"), str):
        raise ValueError("an enrichment domain must name a registered support")
    support = domain["support"]
    if type(adapter) is not SceneAdapter or support not in scene.entities:
        raise ValueError("no supported insertion surface in this adapter")
    if adapter.team and support != "support":
        raise ValueError("team insertion currently supports the registered desk surface only")
    geometry = stage_geometry(adapter, spec_path) if adapter.team else semantic_geometry(scene, support)
    caps = domain_capabilities(scene, domain, geometry)
    if not caps:
        raise ValueError("no eligible reference on the authorised support")
    if caps.keys() & scene.capabilities.keys():
        raise ValueError("insertion factor conflicts with existing capability")
    scene.capabilities.update(caps)
    scene.context.update(enrichment_geometry=geometry, enrichment_domain=domain)
    return digest(domain)


def check_edits(scene, changes):
    inserted = [e for e in changes if e["field"] == "add_obstacle"]
    if not inserted:
        return
    cap = scene.capabilities.get(inserted[0].get("factor"), {})
    geometry = scene.context.get("enrichment_geometry")
    if (not geometry or cap.get("op") != "add_obstacle" or len(inserted) != len(changes)
            or len(inserted) != cap["count"]):
        raise ValueError("domain: insertion exceeds authorised operation or count")
    occupied = list(geometry["occupied"])
    for index, edit in enumerate(inserted):
        entity = edit["value"]
        expected_id = "enrich_" + digest([scene.key, cap["support"], cap["asset"], index])[:16]
        if (edit.get("factor") != inserted[0]["factor"] or edit["entity"] != expected_id
                or expected_id in geometry["reserved_names"] or expected_id in scene.entities
                or entity.get("support") != cap["support"] or entity.get("role") != "distractor"
                or entity.get("asset") != cap["asset"] or entity.get("source") != cap["asset_source"]
                or entity.get("motion") != "static" or entity.get("shape") != "box" or entity.get("yaw_rad") != 0
                or entity.get("size") != cap["size_m"][:2] or entity.get("height_m") != cap["size_m"][2]
                or entity.get("base_z_m") != geometry["top_z_m"] or not vector(entity.get("xy"), 2)):
            raise ValueError("domain: insertion identity, geometry or asset mismatch")
        distance = math.dist(entity["xy"], scene.entities[cap["entity"]]["xy"])
        if not cap["range"][0]-1e-9 <= distance <= cap["range"][1]+1e-9:
            raise ValueError("domain: realised centre distance outside permitted range")
        bbox = validate_box(entity, geometry, cap, occupied)
        ref = scene.context.get("successful_reference")
        if ref and contains(*bbox, ref["initial_hand"]):
            raise ValueError("physical: measured initial hand position inside box")
        if cap["region"] == "observed_hand_samples" and not trace_hits(scene, entity):
            raise ValueError("evidence: realised box misses its verified trajectory region")
        occupied.append(bbox)

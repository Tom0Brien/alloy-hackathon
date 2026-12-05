"""Opt-in planar reconfiguration of complete, static clutter units in a registered capture."""
import math

from adaptive.core import digest, number, realise, sampled_interval
from adaptive.enrichment import validate_box
from adaptive.spatial import separation_factors


def world_box(cache, prim):
    bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if bounds.IsEmpty():
        raise ValueError(f"missing world bounds for {prim.GetPath()}")
    return list(bounds.GetMin()), list(bounds.GetMax())


def bound_unit(source, stage, path, cap_root, registered, blocks, cache):
    from pxr import Usd, UsdGeom, UsdPhysics

    src = source.GetPrimAtPath(path)
    if not src or src.GetParent().GetPath() != cap_root:
        raise ValueError(f"select a complete direct child of the capture root: {path}")
    # Reject incoming as well as outgoing attachment/joint dependencies across the unit.
    for prim in source.Traverse():
        inside = prim.GetPath().HasPrefix(src.GetPath())
        for prop in prim.GetAuthoredProperties():
            targets = prop.GetTargets() if hasattr(prop, "GetTargets") else prop.GetConnections()
            if any(t.HasPrefix(src.GetPath()) != inside for t in targets):
                raise ValueError(f"relationship or connection crosses movable unit {path}: {prop.GetPath()}")
    root = src.GetPath().ReplacePrefix(cap_root, registered)
    unit = stage.GetPrimAtPath(root)
    if not unit or not unit.IsActive():
        raise ValueError(f"missing retained capture unit {path}")
    # Registration can remove a target or visual prim. Never move an incomplete source assembly.
    for original in Usd.PrimRange(src):
        retained = stage.GetPrimAtPath(original.GetPath().ReplacePrefix(cap_root, registered))
        if original.IsA(UsdGeom.Boundable) and (not retained or not retained.IsActive()
                or retained.GetCustomDataByKey("task:role") != "clutter"):
            raise ValueError(f"unretained or non-clutter geometry in movable unit: {original.GetPath()}")
    ancestor = unit.GetParent()
    while ancestor and not ancestor.IsPseudoRoot():
        xf = UsdGeom.Xformable(ancestor)
        invalid_frame = xf and (xf.TransformMightBeTimeVarying() or
                                abs(xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetDeterminant()) < 1e-12)
        if ancestor.HasAPI(UsdPhysics.RigidBodyAPI) or invalid_frame:
            raise ValueError(f"requires static, invertible parent frame at {ancestor.GetPath()}")
        ancestor = ancestor.GetParent()
    members = {}
    for p in Usd.PrimRange(unit):
        xf = UsdGeom.Xformable(p)
        if (not xf or xf.GetResetXformStack() or p.IsInstance() or p.IsInstanceProxy()
                or any(a.GetNumTimeSamples() or a.GetConnections() for a in p.GetAttributes())
                or p.HasAPI(UsdPhysics.RigidBodyAPI) or p.GetAttribute("xformOp:translate:adaptiveLayout")):
            raise ValueError(f"requires static, self-contained clutter transforms at {p.GetPath()}")
        if p.IsA(UsdGeom.Xform) and p.GetCustomDataByKey("task:role") is None:
            continue
        if (p.GetChildren() or not (p.IsA(UsdGeom.Cube) or p.IsA(UsdGeom.Cylinder))
                or p.GetCustomDataByKey("task:role") != "clutter"
                or not p.HasAPI(UsdPhysics.CollisionAPI)
                or UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is False):
            raise ValueError(f"requires retained static protected collision geometry at {p.GetPath()}")
        image = UsdGeom.Imageable(p)
        if image.ComputeVisibility() == UsdGeom.Tokens.invisible or image.ComputePurpose() != UsdGeom.Tokens.default_:
            raise ValueError(f"clutter must share visible default geometry with its controller collider: {p.GetPath()}")
        lo, hi = world_box(cache, p)
        # Ingest rounds SceneSpec bounds to 0.1 mm. A class label alone is ambiguous.
        candidates = [i for i, b in enumerate(blocks) if b["name"] == p.GetCustomDataByKey("task:name")
                      and all(abs(v-w) <= 0.000051 for v,w in zip(lo+hi, b["min"]+b["max"]))]
        if len(candidates) != 1 or candidates[0] in members:
            raise ValueError(f"ambiguous clutter-to-USD binding at {p.GetPath()}")
        members[candidates[0]] = str(p.GetPath())
    if not members:
        raise ValueError(f"no movable clutter geometry at {path}")
    return src, root, members


def configure(adapter, source, stage, grants, spec_path):
    from pxr import Sdf, Usd, UsdGeom
    from adaptive.adapters.enrichment import stage_geometry

    if not isinstance(grants, dict) or not grants:
        raise ValueError("movable_clutter must map complete capture roots to permitted XY offsets in metres")
    cap_root = source.GetDefaultPrim().GetPath()
    registered = Sdf.Path("/Scene/Capture")
    geometry = stage_geometry(adapter, spec_path)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    blocks = adapter.raw["clutter"]
    units = {}
    entities = adapter.scene.entities
    for entity in entities.values():
        if entity.get("role") == "target" and "source" in entity:
            # The registration contract replaces each bound target by an upright rigid cylinder.
            entity["footprint"] = "disk"
    axes = {k: c for k, c in adapter.scene.capabilities.items() if c["op"] != "separation"}
    for path, ranges in sorted(grants.items()):
        if not isinstance(ranges, dict) or not ranges or ranges.keys() - {"x", "y"}:
            raise ValueError(f"declare x and/or y offset bounds for {path}")
        src, root, members = bound_unit(source, stage, path, cap_root, registered, blocks, cache)
        key = f"clutter-{next(iter(members))}" if len(members) == 1 else "assembly-" + digest(path)[:12]
        lo = [min(blocks[i]["min"][a] for i in members) for a in range(3)]
        hi = [max(blocks[i]["max"][a] for i in members) for a in range(3)]
        for i in members:
            del entities[f"clutter-{i}"]
        entities[key] = dict(role="clutter", name=src.GetName(), source=path, support="support",
                             xy=[(lo[a]+hi[a])/2 for a in (0, 1)], size=[hi[a]-lo[a] for a in (0, 1)],
                             members=list(members.values()), footprint="registered_aabb", generation_mobility="authorised planar translation")
        for axis, label in enumerate("xy"):
            if label not in ranges:
                continue
            bounds = ranges[label]
            if (not isinstance(bounds, list) or len(bounds) != 2 or not all(map(number, bounds))
                    or not bounds[0] <= 0 <= bounds[1] or bounds[0] == bounds[1]):
                raise ValueError(f"invalid {label} offset bounds for {path}")
            axes[f"{key}.{label}"] = dict(entity=key, op="translate", axis=axis, range=bounds)
        units[key] = dict(root=str(root), members=members, ranges=ranges)
    adapter.mobility = units
    adapter.mobility_support = geometry
    adapter.scene.capabilities = dict(axes, **separation_factors(entities, axes, endpoint_choices=True))
    adapter.scene.context["generation_mobility"] = grants
    adapter.scene.context["layout_measurements"] = {
        "distance": "Planar centre-to-centre distance in registered metres.",
        "footprint_gap": "Horizontal AABB gap. The assembly uses its members' union bounds.",
        "edge": "Circular support to disk or farthest AABB corner, in metres. AABB values are conservative.",
    }
    adapter.scene.key = digest([adapter.scene.key, grants])
    apply(adapter, stage, adapter.reader(adapter.raw), check_all=True)
    checks = {}
    for factor, cap in list(adapter.scene.capabilities.items()):
        if cap["op"] not in {"translate", "separation"}:
            continue
        movers = list(cap.get("gains", {cap["entity"]: None}))
        cap["layout_grant"] = [key for key in movers if key in units]
        def check(value):
            adapter.validate(realise(adapter.scene, factor, value)[1])
        bounds, audit = sampled_interval(cap["range"], check, neutral=0)
        checks[factor] = audit
        if bounds is None:
            adapter.unsupported[factor] = "No adjacent admissible samples under layout, support and collision checks."
            del adapter.scene.capabilities[factor]
        else:
            cap["range"] = bounds
    adapter.scene.context["layout_geometry_checks"] = checks


def project(adapter, raw, key, xy):
    unit = adapter.mobility[key]
    delta = [x-y for x,y in zip(xy, adapter.scene.entities[key]["xy"], strict=True)]
    for label, offset in zip("xy", delta, strict=True):
        lo, hi = unit["ranges"].get(label, [0, 0])
        if not number(offset) or not lo-1e-10 <= offset <= hi+1e-10:
            raise ValueError(f"{key} exceeds its authorised {label} translation")
    for i in unit["members"]:
        for face in ("min", "max"):
            raw["clutter"][i][face] = [v+d for v, d in zip(adapter.raw["clutter"][i][face], [*delta, 0], strict=True)]


def apply(adapter, stage, spec, check_all=False):
    from pxr import Gf, Usd, UsdGeom
    moving = {}
    for unit in adapter.mobility.values():
        i = next(iter(unit["members"]))
        dx, dy = (spec.clutter[i].min[a]-adapter.raw["clutter"][i]["min"][a] for a in (0, 1))
        prim = stage.GetPrimAtPath(unit["root"])
        if dx or dy:
            xf = UsdGeom.Xformable(prim)
            parent = xf.ComputeParentToWorldTransform(Usd.TimeCode.Default())
            ops = xf.GetOrderedXformOps()
            shift = xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "adaptiveLayout")
            shift.Set(parent.GetInverse().TransformDir(Gf.Vec3d(dx, dy, 0)))
            xf.SetXformOpOrder([shift, *ops])
        if dx or dy or check_all:
            moving[prim.GetPath()] = unit
    if not moving:
        return
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    occupied = [(p.GetPath(), world_box(cache, p)) for p in stage.Traverse()
                if p.IsA(UsdGeom.Boundable) or p.GetCustomDataByKey("task:role") == "goal"]
    for root, unit in moving.items():
        others = [bounds for path, bounds in occupied if not path.HasPrefix(root)]
        bottoms = []
        for i, path in unit["members"].items():
            lo, hi = world_box(cache, stage.GetPrimAtPath(path))
            if any(abs(v-w) > 0.000051 for v,w in zip(lo+hi, [*spec.clutter[i].min,*spec.clutter[i].max])):
                raise ValueError(f"registered collider disagrees with translated SceneSpec at {path}")
            bottoms.append(lo[2])
            box = dict(xy=[(lo[a]+hi[a])/2 for a in (0, 1)], size=[hi[a]-lo[a] for a in (0, 1)],
                       base_z_m=lo[2], height_m=hi[2]-lo[2])
            validate_box(box, adapter.mobility_support, dict(region_xy_m=None, minimum_gap_m=0), others)
        if not math.isclose(min(bottoms), adapter.mobility_support["top_z_m"], rel_tol=0, abs_tol=1e-6):
            raise ValueError(f"cannot verify contact with authorised support for {root}")

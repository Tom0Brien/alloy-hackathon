"""Turn a reconstruction pipeline's scene USD into an evaluation scene (see docs/scene-interface.md).

    ingest_capture("captures/workspace_proto/workspace.usda")   # sidecar picked up from <stem>.ingest.json

Steps: validate the file, assign a role to every object (labels > sidecar > names), normalise the frame
(floor at z = 0, desk centred at the origin with edges along X/Y), complete the physics (legs, rigid cans),
add the robot mount and bin, tag the task contract, validate the derived spec, and write a flattened,
self-contained USD plus an ingest report.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics

from pipeline import build_scene
from pipeline.spec import (
    MOBILE_RADIUS_M,
    ROBOT_FRANKA_PEDESTAL,
    ROLE_CLUTTER,
    ROLE_KEY,
    ROLE_OBSTACLE,
    ROLE_SUPPORT,
    SCENARIO_FOR_ROBOT,
    Block,
    SceneSpec,
    spec_from_dict,
    spec_to_dict,
)

CAPTURE_SCHEMA = "desk-eval/scene@1"
SEMANTIC_ROLE = "semantic:role"
SEMANTIC_CLASS = "semantic:class"
SEMANTIC_CONFIDENCE = "semantic:confidence"
CAPTURE_ROLES = ("support", "target", "clutter", "obstacle", "goal", "visual", "floor")

# Class -> role for objects without semantic:role. Which classes are *targets* is the task's choice
# (``targets``), not the capture's: the reconstruction says what an object is, the evaluation what to move.
CLASS_ROLES = (
    ("support", r"^(desk|desktop|table|tabletop|worktop|bench)$"),
    ("floor", r"^(floor|ground)$"),
)
DEFAULT_TARGETS = ("can",)


def object_class(prim: Usd.Prim) -> str:
    """semantic:class, else a class from the prim name: capture-tool prefixes, instance numbers and part
    suffixes removed (``Object_3_red_bull_can_2`` -> ``red_bull_can``, ``LaptopBase`` -> ``laptop``)."""
    label = _label(prim, SEMANTIC_CLASS)
    if label:
        return str(label).lower()
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", prim.GetName()).lower()
    name = re.sub(r"^(object|assembly)_\d+_?", "", name)
    name = re.sub(r"(_?\d+)+$", "", name)
    name = re.sub(r"_?(base|screen|top|lid|body|part)$", "", name)
    return name.strip("_") or prim.GetName().lower()


def is_target(cls: str, targets) -> bool:
    """Whether a class names a target: a whole word of it matches (``red_bull_can`` is a can, ``candle`` is not)."""
    words = set(re.split(r"[^a-z0-9]+", cls.lower()))
    return any(t.lower() in words or cls.lower() == t.lower() for t in targets)
# Plausible sizes (sorted horizontal dims, height) per class; a mismatch is a warning, not an error.
CLASS_PRIORS = {
    # Axis-aligned footprint of base + open lid: a turned laptop with its lid leaning back measures larger.
    "laptop": {"footprint": ((0.24, 0.48), (0.16, 0.40))},
    "can": {"diameter": (0.04, 0.09), "height": (0.07, 0.25)},
}
DESK_HEIGHT_RANGE = (0.30, 1.10)
DEFAULT_CAN = {"radius": 0.0265, "height": 0.135, "mass": 0.015}


class IngestError(ValueError):
    """The capture cannot be turned into an evaluation scene; the message names the prim or field."""


@dataclass
class Item:
    """One object in the capture: a labelled prim (and its subtree) with a role."""

    path: str
    role: str
    cls: str
    source: str  # semantic | sidecar | name | default
    confidence: float | None = None
    corners: list[Gf.Vec3d] = field(default_factory=list)  # capture frame
    yaw_deg: float = 0.0
    cylinder: tuple[float, float] | None = None  # (radius, height) when the object is a single upright cylinder


@dataclass
class IngestResult:
    name: str
    usd_path: Path
    version: str
    spec: SceneSpec
    report_path: Path
    warnings: list[str]

    @property
    def scenario(self) -> str:
        return self.spec.scenario


def _box_corners(cache: UsdGeom.BBoxCache, prim: Usd.Prim) -> list[Gf.Vec3d]:
    """Oriented-box corners of every gprim in the subtree (exact for rotated objects, unlike a group's AABB)."""
    corners = []
    for p in Usd.PrimRange(prim):
        if not p.IsA(UsdGeom.Gprim) or not p.IsActive():
            continue
        bbox = cache.ComputeWorldBound(p)
        rng, matrix = bbox.GetRange(), bbox.GetMatrix()
        if rng.IsEmpty():
            continue
        lo, hi = rng.GetMin(), rng.GetMax()
        corners += [matrix.Transform(Gf.Vec3d(x, y, z)) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    return corners


def _yaw_of(prim: Usd.Prim) -> float:
    """Yaw (deg) of the object's footprint in the capture frame, folded into [-45, 45).

    Taken from the largest-footprint gprim in the prim's subtree, so a labelled group (desk = top + legs) gets
    its top's orientation rather than the group's own (often identity) transform.
    """
    best, best_area = None, -1.0
    for p in Usd.PrimRange(prim):
        if not p.IsA(UsdGeom.Gprim):
            continue
        m = UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        extent = UsdGeom.Boundable(p).ComputeExtent(Usd.TimeCode.Default()) if p.IsA(UsdGeom.Boundable) else None
        if extent is None and p.IsA(UsdGeom.Cube):
            extent = [Gf.Vec3f(-0.5), Gf.Vec3f(0.5)]
        if not extent:
            continue
        sx = (extent[1][0] - extent[0][0]) * Gf.Vec3d(m[0][0], m[0][1], m[0][2]).GetLength()
        sy = (extent[1][1] - extent[0][1]) * Gf.Vec3d(m[1][0], m[1][1], m[1][2]).GetLength()
        if sx * sy > best_area:
            best, best_area = m, sx * sy
    if best is None:
        return 0.0
    yaw = math.degrees(math.atan2(best[0][1], best[0][0]))
    return (yaw + 45.0) % 90.0 - 45.0


def _cylinder_of(prim: Usd.Prim) -> tuple[float, float] | None:
    """Exact (radius, height) of an upright Z-axis cylinder, from its attributes and scale (rotation-invariant)."""
    if not prim.IsA(UsdGeom.Cylinder):
        return None
    cyl = UsdGeom.Cylinder(prim)
    if cyl.GetAxisAttr().Get() != UsdGeom.Tokens.z:
        return None
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    sx = Gf.Vec3d(m[0][0], m[0][1], m[0][2]).GetLength()
    sy = Gf.Vec3d(m[1][0], m[1][1], m[1][2]).GetLength()
    sz = Gf.Vec3d(m[2][0], m[2][1], m[2][2]).GetLength()
    if abs(m[2][2] / sz) < 0.99:  # tipped over: fall back to the bounding box
        return None
    return float(cyl.GetRadiusAttr().Get()) * (sx + sy) / 2, float(cyl.GetHeightAttr().Get()) * sz


def _label(prim: Usd.Prim, key: str):
    value = prim.GetCustomDataByKey(key)
    return value if value not in (None, "") else None


def check_file(stage: Usd.Stage, path: Path) -> list[str]:
    """File-level requirements; returns warnings and raises IngestError for blockers."""
    warnings = []
    if not stage.GetDefaultPrim():
        raise IngestError(f"{path}: no defaultPrim")
    if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
        raise IngestError(f"{path}: upAxis is {UsdGeom.GetStageUpAxis(stage)}, expected Z")
    if abs(UsdGeom.GetStageMetersPerUnit(stage) - 1.0) > 1e-9:
        raise IngestError(f"{path}: metersPerUnit is {UsdGeom.GetStageMetersPerUnit(stage)}, expected 1")
    for dep in stage.GetRootLayer().GetCompositionAssetDependencies():
        if Path(dep).is_absolute() or "://" in dep:
            raise IngestError(f"{path}: references {dep!r}; use paths relative to the scene file")
    root = stage.GetDefaultPrim()
    schema = _label(root, "desk_eval:schema")
    if schema is None:
        warnings.append(f"no desk_eval:schema on {root.GetPath()} (expected {CAPTURE_SCHEMA!r})")
    elif schema != CAPTURE_SCHEMA:
        raise IngestError(f"schema {schema!r} is not supported (expected {CAPTURE_SCHEMA!r})")
    for key in ("capture:id", "capture:tool", "capture:time"):
        if _label(root, key) is None:
            warnings.append(f"no {key} on {root.GetPath()}: results cannot be traced back to the scan")
    return warnings


def assign_roles(stage: Usd.Stage, sidecar_roles: dict[str, str], targets=DEFAULT_TARGETS) -> tuple[list[Item], list[str]]:
    """One Item per labelled prim (semantic:role or semantic:class; its subtree included) or per unlabelled
    leaf gprim. Role: semantic:role, else the sidecar, else from the class (support / floor / target classes),
    else left empty for the caller to infer from position (clutter on the desk, obstacle on the floor)."""
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy])
    items, warnings = [], []
    it = iter(Usd.PrimRange(stage.GetDefaultPrim()))
    for prim in it:
        if prim == stage.GetDefaultPrim():
            continue
        path = str(prim.GetPath())
        role, source = _label(prim, SEMANTIC_ROLE), "semantic"
        if role is None and path in sidecar_roles:
            role, source = sidecar_roles[path], "sidecar"
        labelled = role is not None or _label(prim, SEMANTIC_CLASS) is not None
        if not labelled and not prim.IsA(UsdGeom.Gprim):
            continue  # an unlabelled group: look at its children
        cls = object_class(prim)
        if role is None:
            role = next((r for r, pattern in CLASS_ROLES if re.search(pattern, cls)), None)
            if role is None and is_target(cls, targets):
                role = "target"
            source = "class" if _label(prim, SEMANTIC_CLASS) else ("name" if role else "default")
        if role is not None and role not in CAPTURE_ROLES:
            raise IngestError(f"{path}: semantic:role {role!r} is not one of {CAPTURE_ROLES}")
        items.append(
            Item(
                path, role or "", str(cls), source, _label(prim, SEMANTIC_CONFIDENCE),
                _box_corners(cache, prim), _yaw_of(prim), _cylinder_of(prim),
            )
        )
        it.PruneChildren()
    return items, warnings


def _aabb(points) -> tuple[list[float], list[float]]:
    xs, ys, zs = zip(*[(p[0], p[1], p[2]) for p in points], strict=True)
    return [min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]


def ingest_capture(
    capture: str | Path,
    sidecar: str | Path | None = None,
    robot: str | None = None,
    targets=None,
    out_dir: str | Path = "build",
    name: str | None = None,
) -> IngestResult:
    capture = Path(capture).resolve()
    if sidecar is None and capture.with_suffix(".ingest.json").exists():
        sidecar = capture.with_suffix(".ingest.json")
    side = json.loads(Path(sidecar).read_text()) if sidecar else {}
    stage = Usd.Stage.Open(str(capture))
    if stage is None:
        raise IngestError(f"{capture}: cannot open as USD")
    warnings = check_file(stage, capture)
    targets = tuple(targets or side.get("targets_classes") or DEFAULT_TARGETS)
    items, role_warnings = assign_roles(stage, side.get("roles", {}), targets)
    warnings += role_warnings

    supports = [i for i in items if i.role == "support"]
    if len(supports) != 1:
        found = [i.path for i in supports]
        raise IngestError(f"expected exactly one support (desk), found {found}; label it semantic:role = 'support'")
    desk = supports[0]
    top_z = max(p[2] for p in desk.corners)

    # Floor: sidecar desk_height > capture metadata > a floor prim > assume z = 0 for a tall desk.
    floor_items = [i for i in items if i.role == "floor"]
    root = stage.GetDefaultPrim()
    if "desk_height" in side:
        floor_z, floor_source = top_z - float(side["desk_height"]), "sidecar desk_height"
    elif _label(root, "desk_eval:floor_z") is not None:
        floor_z, floor_source = float(_label(root, "desk_eval:floor_z")), "desk_eval:floor_z"
    elif floor_items:
        floor_z, floor_source = max(max(p[2] for p in i.corners) for i in floor_items), f"floor prim {floor_items[0].path}"
    elif top_z >= DESK_HEIGHT_RANGE[0]:
        floor_z, floor_source = 0.0, "assumed z = 0"
        warnings.append("no floor given; assuming the floor is at z = 0")
    else:
        raise IngestError(
            f"desk top is at z = {top_z:.3f} and no floor is given: put the floor at z = 0, "
            "add desk_eval:floor_z, or give desk_height in the sidecar"
        )
    desk_height = top_z - floor_z
    if not DESK_HEIGHT_RANGE[0] <= desk_height <= DESK_HEIGHT_RANGE[1]:
        raise IngestError(f"desk height {desk_height:.3f} m is outside {DESK_HEIGHT_RANGE}")

    # Normalise: rotate the desk's edges onto X/Y about its centre, centre it, floor to z = 0.
    yaw = desk.yaw_deg
    to_desk = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), -yaw))
    rotated = [to_desk.Transform(p) for p in desk.corners]
    lo, hi = _aabb(rotated)
    centre_rot = Gf.Vec3d((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0)
    centre = to_desk.GetInverse().Transform(centre_rot)
    capture_to_scene = (
        Gf.Matrix4d().SetTranslate(Gf.Vec3d(-centre[0], -centre[1], 0))
        * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), -yaw))
        * Gf.Matrix4d().SetTranslate(Gf.Vec3d(0, 0, -floor_z))
    )

    def to_scene_xy(xy) -> tuple[float, float]:
        p = capture_to_scene.Transform(Gf.Vec3d(float(xy[0]), float(xy[1]), top_z))
        return round(p[0], 4), round(p[1], 4)

    desk_size = (round(hi[0] - lo[0], 4), round(hi[1] - lo[1], 4))
    half_x, half_y = desk_size[0] / 2, desk_size[1] / 2

    # Roles in the normalised frame; unlabelled objects on the desk are clutter, on the floor obstacles.
    entries, clutter, obstacles, targets = [], [], [], []
    for item in items:
        if not item.corners:
            warnings.append(f"{item.path}: has no geometry; ignored")
            continue
        box_lo, box_hi = _aabb([capture_to_scene.Transform(p) for p in item.corners])
        if item.role not in ("support", "floor", "visual"):
            if item.role == "":
                on_desk = box_lo[2] >= desk_height - 0.02 and abs((box_lo[0] + box_hi[0]) / 2) <= half_x and abs((box_lo[1] + box_hi[1]) / 2) <= half_y
                item.role = ROLE_CLUTTER if on_desk else ROLE_OBSTACLE
                if item.source == "default":  # labelled classes are expected to resolve this way
                    warnings.append(f"{item.path}: no labels; treated as {item.role} from its position")
            block = Block(item.cls or Path(item.path).name, tuple(round(v, 4) for v in box_lo), tuple(round(v, 4) for v in box_hi))
            # An assembly (a laptop's base and open lid) keeps one box per part: one box around the whole
            # laptop would be a solid block as tall as the screen over the keyboard.
            blocks = _part_blocks(stage, item, block.name, capture_to_scene) if item.role in (ROLE_CLUTTER, ROLE_OBSTACLE) else []
            if item.role == ROLE_CLUTTER:
                clutter += [(item, b) for b in blocks or [block]]
            elif item.role == ROLE_OBSTACLE:
                obstacles += [(item, b) for b in blocks or [block]]
            elif item.role == "target":
                targets.append((item, block))
            elif item.role == "goal":
                warnings.append(f"{item.path}: a captured bin is not used yet; the evaluation places its own")
        entries.append(
            {
                "path": item.path,
                "role": item.role,
                "class": item.cls,
                "source": item.source,
                "confidence": item.confidence,
                "min_m": [round(v, 4) for v in box_lo],
                "max_m": [round(v, 4) for v in box_hi],
                "parts": len(item.corners) // 8,
            }
        )
    warnings += _prior_warnings(entries)
    if any(p.IsA(UsdGeom.Cylinder) for p in Usd.PrimRange(stage.GetPrimAtPath(desk.path))):
        warnings.append("round desk: the evaluation treats it as its bounding rectangle when parking a mobile robot")

    # Targets: captured ones become rigid stand-ins; the sidecar can add more (capture frame XY).
    # Sidecar target_overrides (keyed by prim path) correct a detected size or set a mass, e.g. a 70 mm detection
    # of what is known to be a 53 mm slim can. The adaptive generator's sidecars nest them under "adaptive".
    overrides = side.get("target_overrides") or side.get("adaptive", {}).get("target_overrides", {})
    cans = []
    for item, block in targets:
        sx, sy, sz = (block.max[k] - block.min[k] for k in range(3))
        if item.cylinder is None:
            warnings.append(f"{item.path}: class {item.cls!r} is not an upright cylinder; modelled as one from its bounding box")
        radius, height = item.cylinder if item.cylinder else ((sx + sy) / 4, sz)
        mass = DEFAULT_CAN["mass"]
        override = overrides.get(item.path, {})
        if "diameter_m" in override:
            radius = float(override["diameter_m"]) / 2
        if "height_m" in override:
            height = float(override["height_m"])
        mass = float(override.get("mass_kg", mass))
        cans.append(
            {
                "position": [round((block.min[0] + block.max[0]) / 2, 4), round((block.min[1] + block.max[1]) / 2, 4)],
                "radius": round(radius, 4),
                "height": round(height, 4),
                "mass": mass,
                "from": item.path,
                **({"override": override} if override else {}),
            }
        )
    for can in side.get("targets", []):
        cans.append(
            {
                "position": list(to_scene_xy(can["position"])),
                "radius": float(can.get("radius", DEFAULT_CAN["radius"])),
                "height": float(can.get("height", DEFAULT_CAN["height"])),
                "mass": float(can.get("mass", DEFAULT_CAN["mass"])),
                "from": "sidecar",
            }
        )
    if not cans:
        raise IngestError(
            f"no targets of class {list(targets)}: label objects semantic:class (e.g. 'can'), pass --targets, "
            "or list them in the sidecar"
        )

    robot_type = robot or side.get("robot", {}).get("type") or ROBOT_FRANKA_PEDESTAL
    if robot_type not in SCENARIO_FOR_ROBOT:
        raise IngestError(f"unknown robot type {robot_type!r}; choose from {sorted(SCENARIO_FOR_ROBOT)}")
    spec_dict = {
        "name": name or side.get("name") or _slug(capture.stem),
        "desk": {"size": list(desk_size), "height": round(desk_height, 4)},
        "cans": [{k: v for k, v in c.items() if k != "from"} for c in cans],
        "clutter": [{"name": b.name, "min": list(b.min), "max": list(b.max)} for _, b in clutter],
        "obstacles": [{"name": b.name, "min": list(b.min), "max": list(b.max)} for _, b in obstacles],
    }
    bounds = _label(root, "floor_bounds")
    floor_bounds = [to_scene_xy(pt) for pt in bounds] if bounds else None
    _place_robot_and_bin(spec_dict, side, robot_type, to_scene_xy, half_x, half_y, floor_bounds)
    try:
        spec = spec_from_dict(spec_dict)
    except ValueError as exc:
        raise IngestError(f"derived task is not a fair test: {exc}") from exc

    # Build: reference the capture under a normalising transform, tag it, add our parts, flatten.
    out = build_scene.new_stage(spec.name)
    cap = out.DefinePrim("/Scene/Capture", "Xform")
    cap.GetReferences().AddReference(str(capture))
    UsdGeom.Xformable(cap).AddTransformOp().Set(capture_to_scene)
    cap_root = str(stage.GetDefaultPrim().GetPath())

    def scene_path(path: str) -> str:
        return "/Scene/Capture" + path[len(cap_root):]

    out.GetPrimAtPath(scene_path(desk.path)).SetCustomDataByKey(ROLE_KEY, ROLE_SUPPORT)
    for role, group in ((ROLE_CLUTTER, clutter), (ROLE_OBSTACLE, obstacles)):
        for item, block in group:
            prim = out.GetPrimAtPath(scene_path(item.path))
            prim.SetCustomDataByKey(ROLE_KEY, role)
            prim.SetCustomDataByKey("task:name", block.name)
    for item, _ in targets:
        out.GetPrimAtPath(scene_path(item.path)).SetActive(False)  # replaced by a rigid stand-in
    for item in items:
        if item.role in ("visual", "goal"):
            for prim in Usd.PrimRange(out.GetPrimAtPath(scene_path(item.path))):
                for api in (UsdPhysics.CollisionAPI, UsdPhysics.RigidBodyAPI, UsdPhysics.MassAPI):
                    if prim.HasAPI(api):
                        prim.RemoveAPI(api)
            if item.role == "goal":
                out.GetPrimAtPath(scene_path(item.path)).SetActive(False)
    support_bottom = min(capture_to_scene.Transform(p)[2] for p in desk.corners)
    # A captured column (pedestal, legs) from the floor up to the desktop's underside already holds it up.
    columns = [
        e["path"] for e in entries
        if e["path"] != desk.path and e["role"] not in ("target", "visual", "floor")
        and e["min_m"][2] < 0.05 and e["max_m"][2] >= support_bottom - 0.03
        and abs((e["min_m"][0] + e["max_m"][0]) / 2) <= half_x and abs((e["min_m"][1] + e["max_m"][1]) / 2) <= half_y
    ]
    if support_bottom > 0.05 and not columns:  # a floating desktop: give it legs
        build_scene.add_desk_legs(out, "/Scene/DeskLegs", (-half_x, -half_y, half_x, half_y), support_bottom)
        warnings.append(f"desk has no legs in the capture; added legs under its {support_bottom:.2f} m underside")
    build_scene.add_robot_mount(out, spec)
    build_scene.add_bin(out, spec)
    build_scene.add_cans(out, spec)
    meta = {k: _label(root, k) for k in ("capture:id", "capture:tool", "capture:time", "desk_eval:schema")}
    out.GetPrimAtPath("/Scene").SetCustomDataByKey("task:capture", {k: str(v) for k, v in meta.items() if v is not None})

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    usd_path = out_dir / f"{spec.name}.usda"
    usd_path.write_text(out.Flatten().ExportToString())
    version = build_scene.scene_version(usd_path)
    report = {
        "capture": str(capture),
        "sidecar": str(sidecar) if sidecar else None,
        "capture_metadata": meta,
        "scale_check": _scale_check(root),
        "frame": {"desk_yaw_deg": round(yaw, 3), "desk_centre_capture_m": [round(centre[0], 4), round(centre[1], 4)], "floor_z_capture_m": round(floor_z, 4), "floor_from": floor_source},
        "objects": entries,
        "cans": cans,
        "warnings": warnings,
        "scene_usd": str(usd_path),
        "version": version,
        "scenario": spec.scenario,
        "spec": spec_to_dict(spec),
    }
    report_path = out_dir / f"{spec.name}.ingest.json"
    report_path.write_text(json.dumps(report, indent=2))
    (out_dir / f"{spec.name}.spec.json").write_text(json.dumps(spec_to_dict(spec), indent=2))
    return IngestResult(spec.name, usd_path, version, spec, report_path, warnings)


def _place_robot_and_bin(spec_dict, side, robot_type, to_scene_xy, half_x, half_y, floor_bounds=None) -> None:
    """Robot and bin from the sidecar (capture-frame XY), else the nearest free floor spots to sensible defaults."""
    side_robot, side_bin = side.get("robot", {}), side.get("bin")
    mobile = robot_type in MOBILE_RADIUS_M
    desk = ((0.0, 0.0), (half_x, half_y))
    keepouts = [desk] + [
        (((o["min"][0] + o["max"][0]) / 2, (o["min"][1] + o["max"][1]) / 2), ((o["max"][0] - o["min"][0]) / 2, (o["max"][1] - o["min"][1]) / 2))
        for o in spec_dict["obstacles"]
    ]
    if mobile:
        radius = MOBILE_RADIUS_M[robot_type]
        if "start" in side_robot:
            sx, sy = to_scene_xy(side_robot["start"][:2])
            start = [sx, sy, float(side_robot["start"][2]) if len(side_robot["start"]) > 2 else 0.0]
        else:
            sx, sy = _free_spot((-(half_x + 0.9), -(half_y + 0.7)), (radius, radius), radius * 0.2 + 0.05, keepouts, floor_bounds)
            start = [sx, sy, 0.0]
        spec_dict["robot"] = {"type": robot_type, "start": start}
        keepouts.append(((start[0], start[1]), (radius, radius)))
    else:
        mount = list(to_scene_xy(side_robot["mount"])) if "mount" in side_robot else [round(-(half_x + 0.15), 3), 0.0]
        spec_dict["robot_mount"] = {"position": mount}
    if side_bin:
        bin_dict = dict(side_bin)
        bin_dict["center"] = list(to_scene_xy(side_bin["center"]))
        bin_dict.setdefault("inner_size", [0.3, 0.3] if bin_dict.get("surface") == "floor" else [0.22, 0.22])
    elif mobile:
        bin_half = 0.15 + 0.01 + 0.3 * math.tan(math.radians(4))
        centre = _free_spot((half_x + 0.6, -(half_y + 0.45)), (bin_half, bin_half), 0.3, keepouts, floor_bounds)
        bin_dict = {"surface": "floor", "center": list(centre), "inner_size": [0.3, 0.3], "wall_height": 0.3, "wall_thickness": 0.01, "flare_deg": 4}
    else:
        bin_dict = _desk_bin_spot(spec_dict, half_x, half_y)
    spec_dict["bin"] = bin_dict


def _free_spot(preferred, half, clearance, keepouts, floor_bounds=None, step=0.05, span=3.0) -> tuple[float, float]:
    """The grid point nearest ``preferred`` whose box (half extents) clears every keep-out by ``clearance``."""
    from pipeline.spec import _rect_gap

    best = None
    n = int(span / step)
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            x, y = preferred[0] + i * step, preferred[1] + j * step
            if any(_rect_gap((x, y), half, c, h) < clearance for c, h in keepouts):
                continue
            if floor_bounds and not all(_in_polygon((x + sx * half[0], y + sy * half[1]), floor_bounds) for sx in (-1, 1) for sy in (-1, 1)):
                continue
            d = math.dist((x, y), preferred)
            if best is None or d < best[0]:
                best = (d, (round(x, 3), round(y, 3)))
    if best is None:
        raise IngestError(f"no free floor spot near {preferred}; give robot.start / bin.center in the sidecar")
    return best[1]


def _in_polygon(point, polygon) -> bool:
    x, y = point
    inside = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _desk_bin_spot(spec_dict, half_x, half_y) -> dict:
    """The clear desk spot nearest the pedestal that fits a 22 cm bin."""
    inner, outer = 0.22, 0.131
    mount = spec_dict["robot_mount"]["position"]
    clutter = [Block(c["name"], tuple(c["min"]), tuple(c["max"])) for c in spec_dict["clutter"]]
    best = None
    steps = [i * 0.025 for i in range(-40, 41)]
    for x in steps:
        for y in steps:
            if abs(x) > half_x - outer - 0.01 or abs(y) > half_y - outer - 0.01:
                continue
            reach = math.dist((x, y), mount)
            if not 0.3 <= reach <= 0.7:
                continue
            if any(b.rect_gap((x, y), (outer, outer)) < 0.03 for b in clutter):
                continue
            if any(max(abs(c["position"][0] - x), abs(c["position"][1] - y)) - outer < c["radius"] + 0.03 for c in spec_dict["cans"]):
                continue
            if best is None or reach < best[0]:
                best = (reach, (round(x, 3), round(y, 3)))
    if best is None:
        raise IngestError("no clear spot on the desk for the bin; give bin.center in the sidecar")
    return {"surface": "desk", "center": list(best[1]), "inner_size": [inner, inner]}


def _part_blocks(stage: Usd.Stage, item, name: str, capture_to_scene) -> list[Block]:
    """One scene-frame box per gprim when an item has several (else none: the item's own box is used)."""
    prim = stage.GetPrimAtPath(item.path)
    parts = [p for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Gprim) and p.IsActive()] if prim else []
    if len(parts) < 2:
        return []
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy])
    blocks = []
    for k, part in enumerate(parts):
        corners = _box_corners(cache, part)
        if not corners:
            continue
        lo, hi = _aabb([capture_to_scene.Transform(c) for c in corners])
        if all(hi[i] - lo[i] > 1e-4 for i in range(3)):
            blocks.append(Block(f"{name}_{k}", tuple(round(v, 4) for v in lo), tuple(round(v, 4) for v in hi)))
    return blocks


def _prior_warnings(entries: list[dict]) -> list[str]:
    warnings = []
    by_class: dict[str, list[dict]] = {}
    for e in entries:
        by_class.setdefault(e["class"], []).append(e)
    for cls, group in by_class.items():
        prior = CLASS_PRIORS.get(cls)
        if not prior:
            continue
        # A multi-part item (a labelled assembly: laptop base + lid) is one whole object: check it alone.
        # Unlabelled single-part items of one class under one parent (LaptopBase, LaptopScreen) are parts of
        # one object: check their union.
        wholes = [e for e in group if e.get("parts", 1) > 1 or cls == "can"]
        loose: dict[str, list[dict]] = {}
        for e in group:
            if e not in wholes:
                loose.setdefault(e["path"].rsplit("/", 1)[0], []).append(e)
        group = wholes + [
            {
                "path": " + ".join(e["path"] for e in parts),
                "min_m": [min(e["min_m"][k] for e in parts) for k in range(3)],
                "max_m": [max(e["max_m"][k] for e in parts) for k in range(3)],
            }
            for parts in loose.values()
        ]
        for e in group:
            size = [e["max_m"][k] - e["min_m"][k] for k in range(3)]
            horizontal = sorted(size[:2], reverse=True)
            if "footprint" in prior:
                for dim, (lo, hi), label in zip(horizontal, prior["footprint"], ("long", "short"), strict=True):
                    if not lo <= dim <= hi:
                        warnings.append(f"{e['path']}: {cls} {label} side {dim:.3f} m is outside {lo}–{hi} m (fit or scale?)")
            if "diameter" in prior and not prior["diameter"][0] <= horizontal[0] <= prior["diameter"][1]:
                warnings.append(f"{e['path']}: {cls} diameter {horizontal[0]:.3f} m looks implausible")
            if "height" in prior and not prior["height"][0] <= size[2] <= prior["height"][1]:
                warnings.append(f"{e['path']}: {cls} height {size[2]:.3f} m looks implausible")
    return warnings


def _scale_check(root: Usd.Prim) -> dict | None:
    check = _label(root, "scale_check")
    if not check:
        return None
    true_m, measured_m = float(check.get("true_m", 0)), float(check.get("measured_m", 0))
    error = (measured_m - true_m) / true_m if true_m else None
    return {"reference": check.get("reference"), "true_m": true_m, "measured_m": measured_m, "error": round(error, 4) if error is not None else None}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9-]+", "-", text.lower()).strip("-") or "capture"


__all__ = ["IngestError", "IngestResult", "ingest_capture"]

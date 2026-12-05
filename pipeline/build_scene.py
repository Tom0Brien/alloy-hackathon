"""Author a scene USD from a SceneSpec, tagged with the task contract the scenario reads."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics

from pipeline.spec import (
    GOAL_MAX_KEY,
    GOAL_MIN_KEY,
    ROBOT_TYPE_KEY,
    ROLE_GOAL,
    ROLE_KEY,
    ROLE_ROBOT_BASE,
    ROLE_SUPPORT,
    ROLE_TARGET,
    SceneSpec,
)

DESK_COLOR = (0.55, 0.42, 0.3)
LEG_COLOR = (0.2, 0.2, 0.22)
PEDESTAL_COLOR = (0.45, 0.47, 0.5)
BIN_COLOR = (0.13, 0.33, 0.22)  # recycling-bin green plastic
RIM_COLOR = (0.1, 0.26, 0.17)
CAN_COLOR = (0.62, 0.66, 0.74)  # brushed aluminium

DESK_TOP_THICKNESS = 0.03
DESK_LEG = 0.04
DESK_LEG_INSET = 0.05
RIM_HEIGHT = 0.012


def _box(
    stage: Usd.Stage,
    path: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    color,
    rotate_deg: tuple[float, float, float] | None = None,
) -> UsdGeom.Cube:
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xform = UsdGeom.Xformable(cube)
    xform.AddTranslateOp().Set(Gf.Vec3d(*center))
    if rotate_deg is not None:
        xform.AddRotateXYZOp().Set(Gf.Vec3f(*rotate_deg))
    xform.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def build_stage(spec: SceneSpec) -> Usd.Stage:
    """Return an in-memory stage for the spec. Static parts are colliders; cans are rigid bodies."""
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Scene")
    stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().SetCustomDataByKey("task:spec_name", spec.name)

    top = spec.desk.height
    sx, sy = spec.desk.size
    desk = UsdGeom.Xform.Define(stage, "/Scene/Desk")
    desk.GetPrim().SetCustomDataByKey(ROLE_KEY, ROLE_SUPPORT)
    _box(stage, "/Scene/Desk/Top", (0.0, 0.0, top - DESK_TOP_THICKNESS / 2), (sx, sy, DESK_TOP_THICKNESS), DESK_COLOR)
    leg_h = top - DESK_TOP_THICKNESS
    for i, (lx, ly) in enumerate((x, y) for x in (-1, 1) for y in (-1, 1)):
        center = (lx * (sx / 2 - DESK_LEG_INSET), ly * (sy / 2 - DESK_LEG_INSET), leg_h / 2)
        _box(stage, f"/Scene/Desk/Leg_{i}", center, (DESK_LEG, DESK_LEG, leg_h), LEG_COLOR)

    mount = UsdGeom.Xform.Define(stage, "/Scene/RobotMount")
    if spec.mobile:
        # Mobile robot: the mount marks its start pose on the floor.
        sx, sy, yaw = spec.robot.start
        mount.AddTranslateOp().Set(Gf.Vec3d(sx, sy, 0.0))
        mount.AddRotateZOp().Set(math.degrees(yaw))
    else:
        m = spec.mount
        mount_top = m.top(spec.desk)
        mx, my = m.position
        _box(stage, "/Scene/Pedestal", (mx, my, mount_top / 2), (m.pedestal_size, m.pedestal_size, mount_top), PEDESTAL_COLOR)
        mount.AddTranslateOp().Set(Gf.Vec3d(mx, my, mount_top))
    mount.GetPrim().SetCustomDataByKey(ROLE_KEY, ROLE_ROBOT_BASE)
    mount.GetPrim().SetCustomDataByKey(ROBOT_TYPE_KEY, spec.robot.type)

    _add_bin(stage, spec, top if spec.bin.surface == "desk" else 0.0)

    UsdGeom.Scope.Define(stage, "/Scene/Cans")
    for i, can in enumerate(spec.cans):
        cyl = UsdGeom.Cylinder.Define(stage, f"/Scene/Cans/Can_{i}")
        cyl.CreateRadiusAttr(can.radius)
        cyl.CreateHeightAttr(can.height)
        cyl.CreateAxisAttr(UsdGeom.Tokens.z)
        UsdGeom.Xformable(cyl).AddTranslateOp().Set(Gf.Vec3d(can.position[0], can.position[1], top + can.height / 2))
        cyl.CreateDisplayColorAttr([Gf.Vec3f(*CAN_COLOR)])
        prim = cyl.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(can.mass)
        prim.SetCustomDataByKey(ROLE_KEY, ROLE_TARGET)
        prim.SetCustomDataByKey("task:index", i)
    return stage


def _add_bin(stage: Usd.Stage, spec: SceneSpec, top: float) -> None:
    """Open bin: floor, four outward-flared walls overlapping at the corners, and a rim lip."""
    b = spec.bin
    root = UsdGeom.Xform.Define(stage, "/Scene/Bin")
    root.GetPrim().SetCustomDataByKey(ROLE_KEY, ROLE_GOAL)
    cx, cy = b.center
    ix, iy = b.inner_size
    t, h, flare = b.wall_thickness, b.wall_height, b.flare_deg
    spread = h * math.tan(math.radians(flare))  # how far each wall's top leans out
    slant = h / math.cos(math.radians(flare))
    floor_top = top + t
    _box(stage, "/Scene/Bin/Floor", (cx, cy, top + t / 2), (ix + 2 * t, iy + 2 * t, t), BIN_COLOR)
    mid_z = floor_top + h / 2
    rim_z = floor_top + h
    walls = {
        # name: (center, size, rotation) — a positive lean tips the wall's top away from the bin centre
        "WallXPos": ((cx + ix / 2 + t / 2 + spread / 2, cy, mid_z), (t, iy + 2 * (t + spread), slant), (0, flare, 0)),
        "WallXNeg": ((cx - ix / 2 - t / 2 - spread / 2, cy, mid_z), (t, iy + 2 * (t + spread), slant), (0, -flare, 0)),
        "WallYPos": ((cx, cy + iy / 2 + t / 2 + spread / 2, mid_z), (ix + 2 * (t + spread), t, slant), (-flare, 0, 0)),
        "WallYNeg": ((cx, cy - iy / 2 - t / 2 - spread / 2, mid_z), (ix + 2 * (t + spread), t, slant), (flare, 0, 0)),
    }
    for name, (center, size, rotation) in walls.items():
        _box(stage, f"/Scene/Bin/{name}", center, size, BIN_COLOR, rotation)
    ox, oy = ix / 2 + spread + t, iy / 2 + spread + t  # rim centreline
    lip = 2.5 * t
    for name, center, size in (
        ("RimXPos", (cx + ox, cy, rim_z), (lip, 2 * oy + lip, RIM_HEIGHT)),
        ("RimXNeg", (cx - ox, cy, rim_z), (lip, 2 * oy + lip, RIM_HEIGHT)),
        ("RimYPos", (cx, cy + oy, rim_z), (2 * ox + lip, lip, RIM_HEIGHT)),
        ("RimYNeg", (cx, cy - oy, rim_z), (2 * ox + lip, lip, RIM_HEIGHT)),
    ):
        _box(stage, f"/Scene/Bin/{name}", center, size, RIM_COLOR)
    # Goal volume: the bin's opening at rim height, from the floor up to the rim.
    root.GetPrim().SetCustomDataByKey(GOAL_MIN_KEY, Gf.Vec3d(cx - ix / 2 - spread, cy - iy / 2 - spread, top))
    root.GetPrim().SetCustomDataByKey(GOAL_MAX_KEY, Gf.Vec3d(cx + ix / 2 + spread, cy + iy / 2 + spread, rim_z))


def write_scene(spec: SceneSpec, out_dir: str | Path = "build") -> tuple[Path, str]:
    """Write ``<out_dir>/<name>.usda`` and return its path and content-hash version label."""
    stage = build_stage(spec)
    out = Path(out_dir) / f"{spec.name}.usda"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = stage.GetRootLayer().ExportToString()
    out.write_text(text)
    return out, scene_version(out)


def scene_version(path: str | Path) -> str:
    """Immutable Antioch version label derived from the file bytes, so re-publishing is a no-op."""
    return "sha-" + hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def roles(path: str | Path) -> dict[str, list[str]]:
    """Map each task role to the prim paths that carry it (used by tests and as a sanity check)."""
    stage = Usd.Stage.Open(str(path))
    found: dict[str, list[str]] = {}
    for prim in stage.Traverse():
        role = prim.GetCustomDataByKey(ROLE_KEY)
        if role:
            found.setdefault(role, []).append(str(prim.GetPath()))
    return found


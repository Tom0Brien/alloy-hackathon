"""Author a scene USD from a SceneSpec, tagged with the task contract the scenario reads."""

from __future__ import annotations

import hashlib
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics

from pipeline.spec import (
    GOAL_MAX_KEY,
    GOAL_MIN_KEY,
    ROLE_GOAL,
    ROLE_KEY,
    ROLE_ROBOT_BASE,
    ROLE_SUPPORT,
    ROLE_TARGET,
    SceneSpec,
)

DESK_COLOR = (0.55, 0.42, 0.3)
BIN_COLOR = (0.2, 0.45, 0.25)
CAN_COLOR = (0.15, 0.3, 0.7)


def _box(stage: Usd.Stage, path: str, center: tuple[float, float, float], size: tuple[float, float, float], color) -> UsdGeom.Cube:
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xform = UsdGeom.Xformable(cube)
    xform.AddTranslateOp().Set(Gf.Vec3d(*center))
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
    desk = _box(
        stage,
        "/Scene/Desk",
        (0.0, 0.0, top / 2),
        (spec.desk.size[0], spec.desk.size[1], top),
        DESK_COLOR,
    )
    desk.GetPrim().SetCustomDataByKey(ROLE_KEY, ROLE_SUPPORT)

    mount = UsdGeom.Xform.Define(stage, "/Scene/RobotMount")
    mount.AddTranslateOp().Set(Gf.Vec3d(spec.mount.position[0], spec.mount.position[1], top))
    mount.GetPrim().SetCustomDataByKey(ROLE_KEY, ROLE_ROBOT_BASE)

    b = spec.bin
    bin_root = UsdGeom.Xform.Define(stage, "/Scene/Bin")
    bin_root.GetPrim().SetCustomDataByKey(ROLE_KEY, ROLE_GOAL)
    cx, cy = b.center
    ix, iy = b.inner_size
    t, h = b.wall_thickness, b.wall_height
    _box(stage, "/Scene/Bin/Floor", (cx, cy, top + t / 2), (ix + 2 * t, iy + 2 * t, t), BIN_COLOR)
    walls = {
        "WallXNeg": ((cx - ix / 2 - t / 2, cy, top + h / 2), (t, iy + 2 * t, h)),
        "WallXPos": ((cx + ix / 2 + t / 2, cy, top + h / 2), (t, iy + 2 * t, h)),
        "WallYNeg": ((cx, cy - iy / 2 - t / 2, top + h / 2), (ix, t, h)),
        "WallYPos": ((cx, cy + iy / 2 + t / 2, top + h / 2), (ix, t, h)),
    }
    for name, (center, size) in walls.items():
        _box(stage, f"/Scene/Bin/{name}", center, size, BIN_COLOR)
    bin_root.GetPrim().SetCustomDataByKey(GOAL_MIN_KEY, Gf.Vec3d(cx - ix / 2, cy - iy / 2, top))
    bin_root.GetPrim().SetCustomDataByKey(GOAL_MAX_KEY, Gf.Vec3d(cx + ix / 2, cy + iy / 2, top + 0.3))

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


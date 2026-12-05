"""Write a dummy reconstruction output that follows docs/scene-interface.md exactly.

Stands in for the image-to-scene pipeline while it is being built: one labelled USD in an arbitrary capture
frame (floor at z = 0, desk rotated and off-origin), with a desk, clutter, cans, floor obstacles, a
visual-only rug and capture metadata. No sidecar is needed to ingest it.

    uv run python scripts/make_dummy_capture.py            # -> captures/dummy_office/office.usda
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

DESK_YAW_DEG = 12.0  # the scan's desk is not aligned with the capture frame
DESK_CENTRE = (2.1, 1.4)  # nor centred on its origin
DESK_SIZE = (1.4, 0.7)  # length (desk-local x), depth (desk-local y; the front edge is at -y)
DESK_HEIGHT = 0.74
TOP_THICKNESS = 0.03

WOOD, METAL, PLASTIC_DARK, SCREEN, CERAMIC, PAPER, ALUMINIUM, FABRIC = (
    (0.58, 0.44, 0.3),
    (0.22, 0.22, 0.24),
    (0.3, 0.32, 0.35),
    (0.08, 0.1, 0.13),
    (0.85, 0.83, 0.78),
    (0.9, 0.88, 0.8),
    (0.62, 0.66, 0.74),
    (0.25, 0.3, 0.4),
)


class Room:
    def __init__(self, stage: Usd.Stage):
        self.stage = stage
        self.rot = Gf.Rotation(Gf.Vec3d(0, 0, 1), DESK_YAW_DEG)

    def at(self, local_x: float, local_y: float, z: float) -> Gf.Vec3d:
        """Desk-local (x along the desk, y towards the back) to capture frame."""
        xy = self.rot.TransformDir(Gf.Vec3d(local_x, local_y, 0))
        return Gf.Vec3d(DESK_CENTRE[0] + xy[0], DESK_CENTRE[1] + xy[1], z)

    def label(self, prim: Usd.Prim, role: str, cls: str, confidence: float = 0.95, instance: str | None = None):
        prim.SetCustomDataByKey("semantic:role", role)
        prim.SetCustomDataByKey("semantic:class", cls)
        prim.SetCustomDataByKey("semantic:confidence", confidence)
        if instance:
            prim.SetCustomDataByKey("semantic:instance", instance)
        return prim

    def group(self, path: str) -> Usd.Prim:
        return UsdGeom.Xform.Define(self.stage, path).GetPrim()

    def box(self, path: str, centre: Gf.Vec3d, size, color, tilt_deg: float = 0.0, yaw_extra: float = 0.0, collide=True):
        """A fitted box (desk-aligned unless yaw_extra), optionally tilted about its local x axis."""
        cube = UsdGeom.Cube.Define(self.stage, path)
        cube.CreateSizeAttr(1.0)
        orient = (
            Gf.Rotation(Gf.Vec3d(1, 0, 0), tilt_deg)
            * Gf.Rotation(Gf.Vec3d(0, 0, 1), DESK_YAW_DEG + yaw_extra)
        )
        m = Gf.Matrix4d().SetScale(Gf.Vec3d(*size)) * Gf.Matrix4d().SetRotate(orient) * Gf.Matrix4d().SetTranslate(centre)
        UsdGeom.Xformable(cube).AddTransformOp().Set(m)
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        if collide:
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        return cube.GetPrim()

    def cylinder(self, path: str, centre: Gf.Vec3d, radius: float, height: float, color, collide=True):
        cyl = UsdGeom.Cylinder.Define(self.stage, path)
        cyl.CreateRadiusAttr(radius)
        cyl.CreateHeightAttr(height)
        cyl.CreateAxisAttr(UsdGeom.Tokens.z)
        xf = UsdGeom.Xformable(cyl)
        xf.AddTranslateOp().Set(centre)
        xf.AddOrientOp().Set(Gf.Quatf(1, 0, 0, 0))
        xf.AddScaleOp().Set(Gf.Vec3f(1, 1, 1))
        cyl.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        if collide:
            UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
        return cyl.GetPrim()


def build(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    layer = Sdf.Layer.CreateNew(str(path))
    stage = Usd.Stage.Open(layer)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    room = Room(stage)
    root = room.group("/Room")
    stage.SetDefaultPrim(root)
    for key, value in (
        ("desk_eval:schema", "desk-eval/scene@1"),
        ("capture:id", "dummy-office-001"),
        ("capture:tool", "scripts/make_dummy_capture.py (synthetic stand-in for the image-to-scene pipeline)"),
        ("capture:time", "2026-12-05T13:30:00+11:00"),
    ):
        root.SetCustomDataByKey(key, value)
    root.SetCustomDataByKey("scale_check", {"reference": "A4 sheet, long edge", "true_m": 0.297, "measured_m": 0.2964})
    root.SetCustomDataByKey(
        "floor_bounds",
        Vt.Vec2dArray([Gf.Vec2d(-0.5, -1.2), Gf.Vec2d(5.0, -1.2), Gf.Vec2d(5.0, 3.6), Gf.Vec2d(-0.5, 3.6)]),
    )

    # Floor: a thin slab whose top face is z = 0.
    room.label(room.box("/Room/Floor", Gf.Vec3d(2.25, 1.2, -0.01), (5.5, 4.8, 0.02), (0.75, 0.74, 0.72), yaw_extra=-DESK_YAW_DEG), "floor", "floor")

    # Desk: top plus four legs, labelled as one support.
    desk = room.label(room.group("/Room/Desk"), "support", "desk", 0.99)
    del desk
    lx, ly = DESK_SIZE[0] / 2, DESK_SIZE[1] / 2
    room.box("/Room/Desk/Top", room.at(0, 0, DESK_HEIGHT - TOP_THICKNESS / 2), (DESK_SIZE[0], DESK_SIZE[1], TOP_THICKNESS), WOOD)
    leg_h = DESK_HEIGHT - TOP_THICKNESS
    for i, (sx, sy) in enumerate((x, y) for x in (-1, 1) for y in (-1, 1)):
        room.box(f"/Room/Desk/Leg_{i}", room.at(sx * (lx - 0.05), sy * (ly - 0.05), leg_h / 2), (0.04, 0.04, leg_h), METAL)

    # Clutter on the desk: an open 14" laptop, a mug and a notebook.
    room.group("/Room/Clutter")
    laptop = room.label(room.group("/Room/Clutter/Laptop"), "clutter", "laptop", 0.91, "laptop_0")
    del laptop
    base_c = (0.15, 0.05)
    room.box("/Room/Clutter/Laptop/Base", room.at(*base_c, DESK_HEIGHT + 0.009), (0.32, 0.22, 0.018), PLASTIC_DARK)
    lid_tilt, lid_h = -15.0, 0.21  # lid leans back (towards +y) 15 deg from vertical
    hinge_y = base_c[1] + 0.11
    lean = math.sin(math.radians(-lid_tilt)) * lid_h / 2
    room.box(
        "/Room/Clutter/Laptop/Screen",
        room.at(base_c[0], hinge_y + lean, DESK_HEIGHT + 0.018 + math.cos(math.radians(lid_tilt)) * lid_h / 2),
        (0.32, 0.007, lid_h),
        SCREEN,
        tilt_deg=lid_tilt,
    )
    mug = room.cylinder("/Room/Clutter/Mug", room.at(0.5, 0.17, DESK_HEIGHT + 0.05), 0.045, 0.1, CERAMIC)
    room.label(mug, "clutter", "mug", 0.88, "mug_0")
    notebook = room.box("/Room/Clutter/Notebook", room.at(-0.25, 0.14, DESK_HEIGHT + 0.006), (0.21, 0.297, 0.012), PAPER, yaw_extra=8)
    room.label(notebook, "clutter", "notebook", 0.84, "notebook_0")

    # Targets: separate rigid cans (three 250 ml, one 355 ml), cut out of everything else.
    room.group("/Room/Objects")
    cans = [((-0.45, -0.2), 0.0265, 0.135), ((-0.1, -0.22), 0.0265, 0.135), ((0.42, -0.18), 0.033, 0.122), ((0.6, 0.2), 0.0265, 0.135)]
    for i, ((x, y), r, h) in enumerate(cans):
        can = room.cylinder(f"/Room/Objects/Can_{i}", room.at(x, y, DESK_HEIGHT + h / 2), r, h, ALUMINIUM)
        UsdPhysics.RigidBodyAPI.Apply(can)
        UsdPhysics.MassAPI.Apply(can).CreateMassAttr(0.015)
        room.label(can, "target", "can", 0.9 - 0.03 * i, f"can_{i}")

    # Obstacles on the floor: an office chair pushed aside and a filing cabinet.
    room.group("/Room/Obstacles")
    chair = room.box("/Room/Obstacles/Chair", room.at(-1.05, 0.45, 0.45), (0.55, 0.55, 0.9), FABRIC, yaw_extra=25)
    room.label(chair, "obstacle", "chair", 0.86, "chair_0")
    cabinet = room.box("/Room/Obstacles/Cabinet", room.at(1.5, 1.0, 0.36), (0.45, 0.6, 0.72), METAL)
    room.label(cabinet, "obstacle", "cabinet", 0.93, "cabinet_0")

    # Looks only: a rug under the desk area, no physics.
    room.group("/Room/Visual")
    rug = room.box("/Room/Visual/Rug", room.at(0, -0.3, 0.002), (2.4, 1.8, 0.004), (0.45, 0.2, 0.18), collide=False)
    room.label(rug, "visual", "rug", 0.8)

    layer.Save()
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default="captures/dummy_office/office.usda")
    print(build(Path(parser.parse_args().out)))


if __name__ == "__main__":
    main()

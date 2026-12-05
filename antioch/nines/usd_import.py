# /// script
# requires-python = ">=3.10"
# dependencies = ["usd-core"]
# ///
"""
usd_import.py: turn the image back end's USD scene (.usda / .usd / .usdc) into environment.json for antioch_api.

    uv run nines/usd_import.py scene.usda                       # prints what it found, writes scene.environment.json
    uv run nines/usd_import.py scene.usda --robot-base 0.05,0.30,-90 --out inputs/environments/bench.json

antioch_api.py calls this automatically when the environment you pass ends in .usda / .usd / .usdc.

What it reads from the USD:
  units        metersPerUnit (cm, mm ... all fine) and upAxis (Y-up or Z-up)
  objects      every Cube, Sphere, Cylinder, Capsule, Cone and Mesh. Primitives keep their shape;
               anything else becomes a box the size of its bounding box (good enough for grasp planning)
  pose         x, y and heading (yaw) on the table; height is recomputed (objects rest on the table)
  movable      RigidBodyAPI -> movable; collider only -> fixed; neither -> movable if smaller than
               --movable-max (default 30 cm), else fixed
  mass         UsdPhysics.MassAPI mass, else --default-mass
  friction     bound physics material (UsdPhysics.MaterialAPI), else --default-friction
  names        prim names in lower case (a generic "mesh"/"geom" child takes its parent's name).
               The task and adverse files must use these names: the converter prints them.
  robot base   a prim whose name contains so101 / robot / arm (or --robot-base x,y,yaw_deg)
  skipped      table, floor, ground, plane, wall, light, camera prims, anything bigger than --max-size,
               and everything under the robot prim
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

SKIP_WORDS = ("table", "floor", "ground", "plane", "wall", "room", "light", "camera", "background", "sky")
ROBOT_WORDS = ("so101", "so_101", "so-101", "robot", "arm")


def environment_from_usd(path, robot_base=None, movable_max=0.30, max_size=0.6, default_mass=0.05,
                         default_friction=0.8, robot_prim=None) -> tuple[dict, list[str]]:
    """Return (environment dict, notes). robot_base = (x, y, yaw_deg) in metres to override the USD."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise ValueError(f"could not open {path}")
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 0.01  # USD's default unit is centimetres
    up = UsdGeom.GetStageUpAxis(stage)
    notes = [f"units: {mpu} m per unit, up axis {up}"]
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])

    def to_table(v):
        """USD point (stage units, Y- or Z-up) -> metres, Z-up, x/y on the table."""
        x, y, z = (float(c) * mpu for c in v)
        return (x, -z, y) if up == UsdGeom.Tokens.y else (x, y, z)

    def heading(m: Gf.Matrix4d) -> float:
        ax = m.TransformDir(Gf.Vec3d(1, 0, 0))
        hx, hy, _ = to_table(ax)
        return math.degrees(math.atan2(hy, hx)) if abs(hx) + abs(hy) > 1e-9 else 0.0

    def world_scale(m: Gf.Matrix4d):
        return [m.TransformDir(Gf.Vec3d(*e)).GetLength() * mpu for e in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]

    # robot base
    robot_path = None
    for prim in stage.Traverse():
        name = prim.GetName().lower()
        if (robot_prim and str(prim.GetPath()) == robot_prim) or (not robot_prim and any(w in name for w in ROBOT_WORDS)):
            robot_path = prim.GetPath()
            m = cache.GetLocalToWorldTransform(prim)
            rx, ry, _ = to_table(m.ExtractTranslation())
            base = {"xy": [round(rx, 4), round(ry, 4)], "yaw_deg": round(heading(m), 2)}
            notes.append(f"robot base from prim {robot_path}: {base}")
            break
    else:
        base = {"xy": [0.0, 0.0], "yaw_deg": 0.0}
        if not robot_base:
            notes.append("WARNING: no robot prim found; assuming the robot base is at the origin facing +x "
                         "(pass --robot-base x,y,yaw_deg to set it)")
    if robot_base:
        base = {"xy": [float(robot_base[0]), float(robot_base[1])], "yaw_deg": float(robot_base[2])}
        notes.append(f"robot base from --robot-base: {base}")

    objects, used = [], set()
    shapes = ("Cube", "Sphere", "Cylinder", "Capsule", "Cone", "Mesh")
    for prim in stage.Traverse():
        t = prim.GetTypeName()
        if t not in shapes or not prim.IsActive():
            continue
        p = prim.GetPath()
        if robot_path is not None and p.HasPrefix(robot_path):
            continue
        label = " ".join(str(q.name).lower() for q in p.GetPrefixes())
        if any(w in label for w in SKIP_WORDS):
            notes.append(f"skipped {p} (looks like scenery)")
            continue
        m = cache.GetLocalToWorldTransform(prim)
        sx, sy, sz = world_scale(m)
        if up == UsdGeom.Tokens.y:  # a Y-up object's local z is the table's -y; heights are local y
            sx, sy, sz = sx, sz, sy
        cx, cy, _ = to_table(m.ExtractTranslation())
        yaw = heading(m)
        o = {"name": None, "xy": None, "yaw_deg": round(yaw, 2)}
        if t == "Cube":
            size = UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0
            o.update(shape="box", size=[round(size * sx, 4), round(size * sy, 4), round(size * sz, 4)])
        elif t == "Sphere":
            r = UsdGeom.Sphere(prim).GetRadiusAttr().Get() or 1.0
            o.update(shape="sphere", radius=round(r * max(sx, sy, sz), 4))
        elif t == "Cylinder" and (UsdGeom.Cylinder(prim).GetAxisAttr().Get() or "Z") == ("Y" if up == "Y" else "Z"):
            g = UsdGeom.Cylinder(prim)
            o.update(shape="cylinder", radius=round((g.GetRadiusAttr().Get() or 1.0) * max(sx, sy), 4),
                     height=round((g.GetHeightAttr().Get() or 2.0) * sz, 4))
        else:  # mesh, capsule, cone, lying cylinder: an oriented bounding box
            rng = bbox.ComputeLocalBound(prim).GetRange()
            mn, mx = rng.GetMin(), rng.GetMax()
            ext = [(mx[i] - mn[i]) for i in range(3)]
            ex, ey, ez = ext[0] * sx, ext[1] * sy, ext[2] * sz
            if up == UsdGeom.Tokens.y:
                ex, ey, ez = ext[0] * sx, ext[2] * sy, ext[1] * sz
            ctr = m.Transform(Gf.Vec3d(*[(mn[i] + mx[i]) / 2 for i in range(3)]))
            cx, cy, _ = to_table(ctr)
            o.update(shape="box", size=[round(ex, 4), round(ey, 4), round(ez, 4)])
            notes.append(f"{p}: {t} approximated as a {o['size']} m box")
        dims = o.get("size") or [2 * o["radius"], 2 * o["radius"], o.get("height", 2 * o["radius"])]
        if max(dims) > max_size or min(dims) <= 0:
            notes.append(f"skipped {p}: size {[round(d, 3) for d in dims]} m (too big to be a task object)")
            continue
        o["xy"] = [round(cx, 4), round(cy, 4)]
        name = re.sub(r"[^A-Za-z0-9_]", "_", prim.GetName()).lower() or "object"
        if name in ("mesh", "geom", "cube", "sphere", "cylinder", "collision", "visual") and p.GetParentPath().name:
            name = re.sub(r"[^A-Za-z0-9_]", "_", p.GetParentPath().name).lower()  # use the parent's name
        base_name, k = name, 2
        while name in used:
            name, k = f"{base_name}_{k}", k + 1
        used.add(name)
        o["name"] = name
        body = next((q for q in [prim, *_ancestors(prim)] if q.HasAPI(UsdPhysics.RigidBodyAPI)), None)
        if body is not None:
            o["movable"] = True
        elif prim.HasAPI(UsdPhysics.CollisionAPI):
            o["movable"] = False
        else:
            o["movable"] = max(dims) <= movable_max
        mass_src = next((q for q in [prim, *_ancestors(prim)] if q.HasAPI(UsdPhysics.MassAPI)), None)
        mass = UsdPhysics.MassAPI(mass_src).GetMassAttr().Get() if mass_src is not None else None
        o["mass_kg"] = round(float(mass), 4) if mass else default_mass
        o["friction"] = default_friction
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        if mat and mat.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
            f = UsdPhysics.MaterialAPI(mat.GetPrim()).GetDynamicFrictionAttr().Get()
            if f is not None:
                o["friction"] = round(float(f), 3)
        objects.append(o)
    if not objects:
        raise ValueError("no usable objects found in the USD (see notes)")
    env = {"source": f"converted from {Path(path).name}", "frame": "usd", "robot_base": base, "objects": objects}
    return env, notes


def _ancestors(prim):
    p = prim.GetParent()
    while p and p.IsValid() and str(p.GetPath()) != "/":
        yield p
        p = p.GetParent()


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("usd")
    a.add_argument("--out", help="where to write environment JSON (default: next to the USD)")
    a.add_argument("--robot-base", help="x,y,yaw_deg of the robot base, in metres/degrees on the table")
    a.add_argument("--robot-prim", help="exact prim path of the robot, if its name isn't obvious")
    a.add_argument("--movable-max", type=float, default=0.30)
    a.add_argument("--max-size", type=float, default=0.6)
    a.add_argument("--default-mass", type=float, default=0.05)
    a.add_argument("--default-friction", type=float, default=0.8)
    args = a.parse_args()
    rb = [float(v) for v in args.robot_base.split(",")] if args.robot_base else None
    env, notes = environment_from_usd(args.usd, rb, args.movable_max, args.max_size, args.default_mass,
                                      args.default_friction, args.robot_prim)
    for n in notes:
        print(f"  {n}")
    print(f"robot base: {env['robot_base']}")
    for o in env["objects"]:
        dims = o.get("size") or {k: o[k] for k in ("radius", "height") if k in o}
        print(f"  {o['name']:<16} {o['shape']:<8} {dims}  at {o['xy']}  yaw {o['yaw_deg']:+.0f}  "
              f"{'movable' if o['movable'] else 'fixed  '}  {o['mass_kg']} kg  mu {o['friction']}")
    out = Path(args.out) if args.out else Path(args.usd).with_suffix(".environment.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(env, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

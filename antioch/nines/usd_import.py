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

Task tags (optional; on the prim or any parent Xform). With them, antioch_api can take the task from the USD
(pass "auto" as the task):
  custom string nines:role = "target"       the object to move          (several targets = several steps)
  custom string nines:action = "pick_place" on the target (default pick_place)
  custom string nines:role = "goal"         where it goes: an object (placed on top of it, at its angle)
                                            or an empty Xform marker (placed on the table there)
  custom string nines:goal = "tray"         on a target, if there is more than one goal
  custom double nines:tolerance_m = 0.01    on the goal (default 0.01 m)
  custom double nines:tolerance_deg = 15    on the goal (default 15 deg)
  custom string nines:role = "ignore"       leave this prim out

The team's scene contract (docs/scene-interface.md) works too, so the web app's and the pipeline's USDs need no
extra tags. Roles come from customData task:role, else semantic:role, else the sidecar next to the USD
(<scene>.ingest.json: "roles" keyed by prim path):
  target -> target (always movable)    support / floor / visual -> left out    robot_base -> the robot base
  clutter / obstacle -> ordinary objects (they must stay put)
  the sidecar's bin.center (no goal prim)  -> a goal marker "goal_bin" for every target
Names come from customData semantic:instance when present (e.g. red_bull_can_1).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

SKIP_WORDS = ("table", "floor", "ground", "plane", "wall", "room", "light", "camera", "background", "sky")
ROBOT_WORDS = ("so101", "so_101", "so-101", "robot", "arm")


TEAM_ROLES = {"target": "target", "goal": "goal", "support": "ignore", "floor": "ignore", "visual": "ignore",
              "robot_base": "robot", "clutter": "", "obstacle": ""}


def environment_from_usd(path, robot_base=None, movable_max=0.30, max_size=0.6, default_mass=0.05,
                         default_friction=0.8, robot_prim=None, sidecar=None) -> tuple[dict, list[str]]:
    """Return (environment dict, notes). robot_base = (x, y, yaw_deg) in metres to override the USD.
    sidecar: the team's <scene>.ingest.json (default: next to the USD, if present)."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise ValueError(f"could not open {path}")
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 0.01  # USD's default unit is centimetres
    up = UsdGeom.GetStageUpAxis(stage)
    notes = [f"units: {mpu} m per unit, up axis {up}"]
    side_path = Path(sidecar) if sidecar else Path(path).with_suffix(".ingest.json")
    side = json.loads(side_path.read_text(encoding="utf-8-sig")) if side_path.exists() else {}
    side_roles = side.get("roles", {})
    if side:
        notes.append(f"sidecar {side_path.name}: {len(side_roles)} role(s)")

    def team_role(q):
        """The team contract's role for this prim: customData task:role, semantic:role, then the sidecar."""
        value = q.GetCustomDataByKey("task:role") or q.GetCustomDataByKey("semantic:role") \
            or side_roles.get(str(q.GetPath()))
        return None if value is None else TEAM_ROLES.get(str(value), "")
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
        if (robot_prim and str(prim.GetPath()) == robot_prim) or (not robot_prim and (
                team_role(prim) == "robot" or any(w in name for w in ROBOT_WORDS))):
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

    def tag(prim, name):
        """A nines:* attribute on the prim or the nearest parent that has it."""
        for q in [prim, *_ancestors(prim)]:
            a = q.GetAttribute(f"nines:{name}")
            if a and a.HasAuthoredValue():
                return a.Get()
            if name == "role" and team_role(q) is not None:
                return team_role(q)
        return None

    markers, roles = {}, {}  # roles: name -> (role, prim) for task building
    for prim in stage.Traverse():  # goal markers: tagged prims with no geometry of their own
        if prim.GetTypeName() in ("Xform", "Scope", "") and prim.GetAttribute("nines:role") \
                and prim.GetAttribute("nines:role").Get() == "goal" \
                and not any(c.GetTypeName() in ("Cube", "Sphere", "Cylinder", "Capsule", "Cone", "Mesh")
                            for c in Usd.PrimRange(prim)):
            m = cache.GetLocalToWorldTransform(prim)
            gx, gy, _ = to_table(m.ExtractTranslation())
            mname = re.sub(r"[^A-Za-z0-9_]", "_", prim.GetName()).lower()
            markers[mname] = {"xy": [round(gx, 4), round(gy, 4)], "yaw_deg": round(heading(m), 2)}
            roles[mname] = ("goal", prim)
            notes.append(f"goal marker {prim.GetPath()} -> '{mname}' at {markers[mname]['xy']}")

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
        if tag(prim, "role") == "ignore":
            notes.append(f"skipped {p} (nines:role = ignore)")
            continue
        if any(w in label for w in SKIP_WORDS) and tag(prim, "role") not in ("target", "goal"):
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
        instance = prim.GetCustomDataByKey("semantic:instance")  # the team contract's object name
        name = re.sub(r"[^A-Za-z0-9_]", "_", str(instance or prim.GetName())).lower() or "object"
        if not instance and name in ("mesh", "geom", "cube", "sphere", "cylinder", "collision", "visual") \
                and p.GetParentPath().name:
            name = re.sub(r"[^A-Za-z0-9_]", "_", p.GetParentPath().name).lower()  # use the parent's name
        base_name, k = name, 2
        while name in used:
            name, k = f"{base_name}_{k}", k + 1
        used.add(name)
        o["name"] = name
        if tag(prim, "role") in ("target", "goal"):
            roles[name] = (tag(prim, "role"), prim)
        body = next((q for q in [prim, *_ancestors(prim)] if q.HasAPI(UsdPhysics.RigidBodyAPI)), None)
        if body is not None:
            o["movable"] = True
        elif prim.HasAPI(UsdPhysics.CollisionAPI):
            o["movable"] = False
        else:
            o["movable"] = max(dims) <= movable_max
        if tag(prim, "role") == "target":
            o["movable"] = True  # a target is picked up, even if the capture gave it only a collider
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
    if side.get("bin") and not any(r == "goal" for r, _ in roles.values()):
        bx, by = (float(v) for v in side["bin"]["center"][:2])  # metres, the USD's (Z-up) frame
        markers["goal_bin"] = {"xy": [round(bx, 4), round(by, 4)], "yaw_deg": 0.0}
        roles["goal_bin"] = ("goal", None)
        notes.append(f"goal marker 'goal_bin' from the sidecar's bin at {markers['goal_bin']['xy']}")
    env = {"source": f"converted from {Path(path).name}", "frame": "usd", "robot_base": base, "objects": objects}
    if markers:
        env["markers"] = markers
    targets = [n for n, (r, _) in roles.items() if r == "target"]
    goals = [n for n, (r, _) in roles.items() if r == "goal"]
    if targets:
        steps = []
        for t in targets:
            want = tag(roles[t][1], "goal")
            g = (str(want).lower() if want else (goals[0] if len(goals) == 1 else None))
            if g is None or g not in goals:
                notes.append(f"WARNING: target '{t}' has no unambiguous goal (tag one prim nines:role = goal, "
                             f"or set nines:goal on the target); goals found: {goals}")
                continue
            gp = roles[g][1]
            step = {"type": str(tag(roles[t][1], "action") or "pick_place"), "object": t,
                    "goal": {"marker": g} if g in markers else {"object": g},
                    "tolerance": {"pos_m": float((tag(gp, "tolerance_m") if gp is not None else None) or 0.01),
                                  "yaw_deg": float((tag(gp, "tolerance_deg") if gp is not None else None) or 15.0)}}
            steps.append(step)
            notes.append(f"task step from tags: {step['type']} '{t}' -> '{g}'")
        if steps:
            env["task"] = {"name": "; ".join(f"{s_['type']} {s_['object']} -> "
                                             f"{s_['goal'].get('object') or s_['goal'].get('marker')}" for s_ in steps),
                           "steps": steps}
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
    if env.get("task"):
        print(f"task from tags: {env['task']['name']}")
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

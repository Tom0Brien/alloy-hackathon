"""
Nines core: task-generic scenes, tasks, worlds, planning, MuJoCo runs and checks for the SO-101.

Contracts (what teammates produce):

scene.json  (step 1, from the photo; metres and degrees, in the ROBOT's frame: x forward, y left)
  {"objects": [
     {"name": "marker", "shape": "box", "size": [0.115, 0.016, 0.016],      # full lengths x, y, z
      "xy": [0.21, 0.02], "yaw_deg": 0, "mass_kg": 0.03, "friction": 0.8,
      "movable": true, "yaw": "any"},                                       # "any" = could lie at any angle
     {"name": "mug", "shape": "cylinder", "radius": 0.04, "height": 0.09,
      "xy": [0.14, 0.11], "mass_kg": 0.25, "friction": 0.6, "movable": true},
     {"name": "block", "shape": "box", "size": [0.05, 0.05, 0.05], "xy": [0.3, -0.1], "movable": false}],
   "uncertainty": {"pos_sd_m": [0.010, 0.018], "yaw_sd_deg": 10, "mass_rel": 0.3, "friction": [0.4, 1.2],
                   "camera": {"bias_m": [0.006, -0.009, 0], "noise_m": 0.0015,
                              "yaw_bias_deg": 8, "yaw_noise_deg": 2}}}       # every key optional

task.json   (step 2, from the sentence)
  {"name": "put the marker in the slot",
   "steps": [{"type": "pick_place", "object": "marker",
              "goal": {"xy": [0.12, 0.17], "yaw_deg": 45}, "tolerance": {"pos_m": 0.008, "yaw_deg": 12}}],
   "checks": [...]}      # optional; default: lifted + at_pose per step, undisturbed for every other movable object

Check types: lifted {object, min_z} | at_pose {object, xy, yaw_deg?, pos_tol_m, yaw_tol_deg} |
             undisturbed {object, tol_m, max_tilt_deg} | upright {object, max_tilt_deg}

A world is one concrete, randomised version of the scene:
  {"seed": 3, "objects": {"marker": {"x":..,"y":..,"yaw_deg":..,"mass_kg":..,"friction":..}, ...},
   "camera": {"dx":..,"dy":..,"dz":..,"dyaw_deg":..}}
sample_world(scene, seed) draws one; param_space(scene) + world_from_z(scene, z) let the hunter
search worlds as a vector z ~ N(0, I) (z = 0 is the nominal world, |z| = 1 is one standard deviation).
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import mujoco
import numpy as np

try:
    from . import so101_pick as sp
except ImportError:
    import so101_pick as sp

HOME = sp.TAUGHT_ABOVE
GRIP_OPEN, GRIP_CLOSED, GRIP_RELEASE = sp.GRIP_OPEN, sp.GRIP_CLOSED, sp.GRIP_RELEASE
DEFAULT_UNCERTAINTY = {"pos_sd_m": [0.010, 0.018], "yaw_sd_deg": 10.0, "mass_rel": 0.3, "friction": [0.4, 1.2],
                       "camera": {"bias_m": [0.006, -0.009, 0.0], "noise_m": 0.0015,
                                  "yaw_bias_deg": 8.0, "yaw_noise_deg": 2.0}}
THETA_DEFAULT = {"dx": 0.0, "dy": 0.0, "yaw_gain": 1.0, "yaw_offset_deg": 0.0}


def wrap90(deg):
    return (deg + 90.0) % 180.0 - 90.0


def load(x) -> dict:
    """A dict, or a path to a JSON file."""
    return copy.deepcopy(x) if isinstance(x, dict) else json.loads(Path(x).read_text())


# ---------------------------------------------------------------- objects
def rest_z(o) -> float:
    return {"box": lambda: o["size"][2] / 2, "cylinder": lambda: o["height"] / 2,
            "sphere": lambda: o["radius"]}[o["shape"]]()


def grasp_z(o) -> float:
    return min(rest_z(o), 0.035)  # fingers reach about 3.5 cm down an object


def grip_width(o) -> float:
    return min(o["size"][0], o["size"][1]) if o["shape"] == "box" else 2 * o["radius"]


def jaw_yaw(o, yaw_deg):
    """Angle to pass to grasp_pose so the jaws close across the object's narrow side (None = any roll)."""
    if o["shape"] != "box" or yaw_deg is None:
        return None
    return yaw_deg if o["size"][0] >= o["size"][1] else yaw_deg + 90.0


def objects(scene) -> dict:
    return {o["name"]: o for o in scene["objects"]}


# ---------------------------------------------------------------- worlds
def param_space(scene) -> list[tuple[str, str, tuple]]:
    """Every random number in a world: (path, kind, args). kind 'normal' = (mean, sd), 'uniform' = (lo, hi)."""
    u = {**DEFAULT_UNCERTAINTY, **scene.get("uncertainty", {})}
    cam = {**DEFAULT_UNCERTAINTY["camera"], **u.get("camera", {})}
    out = []
    for o in scene["objects"]:
        if not o.get("movable", True):
            continue
        n = o["name"]
        out += [(f"objects.{n}.x", "normal", (o["xy"][0], u["pos_sd_m"][0])),
                (f"objects.{n}.y", "normal", (o["xy"][1], u["pos_sd_m"][1]))]
        if o["shape"] == "box":
            out.append((f"objects.{n}.yaw_deg", "uniform", (-90.0, 90.0)) if o.get("yaw") == "any"
                       else (f"objects.{n}.yaw_deg", "normal", (o.get("yaw_deg", 0.0), u["yaw_sd_deg"])))
        m0 = o.get("mass_kg", 0.05)
        out += [(f"objects.{n}.mass_kg", "uniform", (m0 * (1 - u["mass_rel"]), m0 * (1 + u["mass_rel"]))),
                (f"objects.{n}.friction", "uniform", tuple(u["friction"]))]
    out += [("camera.dx", "normal", (cam["bias_m"][0], cam["noise_m"])),
            ("camera.dy", "normal", (cam["bias_m"][1], cam["noise_m"])),
            ("camera.dz", "normal", (cam["bias_m"][2], cam["noise_m"])),
            ("camera.dyaw_deg", "normal", (cam["yaw_bias_deg"], cam["yaw_noise_deg"]))]
    return out


def world_from_z(scene, z, seed=None) -> dict:
    """Map a standard-normal vector z (one entry per param_space row) to a world."""
    w = {"seed": seed, "objects": {}, "camera": {}}
    for o in scene["objects"]:
        w["objects"][o["name"]] = {"x": o["xy"][0], "y": o["xy"][1], "yaw_deg": o.get("yaw_deg", 0.0),
                                   "mass_kg": o.get("mass_kg", 0.05), "friction": o.get("friction", 0.8)}
    for (path, kind, a), zj in zip(param_space(scene), np.asarray(z, dtype=float)):
        if kind == "normal":
            v = a[0] + a[1] * float(np.clip(zj, -3, 3))
        else:
            v = a[0] + (a[1] - a[0]) * 0.5 * (1 + math.erf(zj / math.sqrt(2)))
        parts = path.split(".")
        if parts[0] == "objects":
            w["objects"][parts[1]][parts[2]] = float(v)
        else:
            w["camera"][parts[1]] = float(v)
    return w


def sample_world(scene, seed: int) -> dict:
    return world_from_z(scene, np.random.default_rng(seed).standard_normal(len(param_space(scene))), seed)


# ---------------------------------------------------------------- MuJoCo model of a scene
def build_model(scene, model_path=sp.DEFAULT_MODEL) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(model_path))
    wb = spec.worldbody
    wb.add_light(pos=[0, 0, 3.5], dir=[0, 0, -1])
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.25, 0.3, 0.35, 1])
    colours = [[0.9, 0.3, 0.2, 1], [0.2, 0.5, 0.9, 1], [0.9, 0.7, 0.2, 1], [0.5, 0.8, 0.4, 1]]
    for k, o in enumerate(scene["objects"]):
        a = math.radians(o.get("yaw_deg", 0.0))
        body = wb.add_body(name=o["name"], pos=[*o["xy"], rest_z(o)], quat=[math.cos(a / 2), 0, 0, math.sin(a / 2)])
        if o.get("movable", True):
            body.add_freejoint(name=o["name"])
        geom = dict(name=o["name"], rgba=colours[k % len(colours)] if o.get("movable", True) else [0.6, 0.6, 0.6, 1],
                    friction=[o.get("friction", 0.8), 0.03, 0.003], condim=3, solref=[0.01, 1],
                    mass=o.get("mass_kg", 0.05))
        if o["shape"] == "box":
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[s / 2 for s in o["size"]], **geom)
        elif o["shape"] == "cylinder":
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[o["radius"], o["height"] / 2, 0], **geom)
        elif o["shape"] == "sphere":
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[o["radius"], 0, 0], **geom)
        else:
            raise ValueError(f"unknown shape {o['shape']}")
    return spec.compile()


_REF_KIN = {}


def make_kin(model, model_path=sp.DEFAULT_MODEL) -> sp.Kinematics:
    """The practice code's IK, re-used on any scene (the gripper calibration is a property of the robot)."""
    if model_path not in _REF_KIN:
        _REF_KIN[model_path] = sp.Kinematics(sp.build_model(model_path))
    ref = _REF_KIN[model_path]
    k = sp.Kinematics.__new__(sp.Kinematics)
    k.m, k.d, k.gb = model, mujoco.MjData(model), model.body("gripper").id
    k.lo, k.hi = model.jnt_range[:5, 0].copy(), model.jnt_range[:5, 1].copy()
    for name in ("grasp_local", "jaw_local", "down_local", "hold_local"):
        setattr(k, name, getattr(ref, name).copy())
    return k


def hold_point(kin, o) -> np.ndarray:
    """Where a held object's grasp height sits in the hand: pushed against the fixed jaw, so it depends on width."""
    return kin.hold_local + kin.jaw_local * (grip_width(o) - 0.016) / 2


def apply_world(model, data, scene, world) -> dict:
    """Put the MuJoCo model into `world`. Returns what the camera reports: {name: (xyz, yaw_deg)}."""
    obs, cam = {}, world["camera"]
    for o in scene["objects"]:  # physics first: mj_setConst resets the state, so poses come after it
        n, wo = o["name"], world["objects"][o["name"]]
        gid, bid = model.geom(n).id, model.body(n).id
        model.geom_friction[gid][0] = wo["friction"]
        if o.get("movable", True):
            scale = wo["mass_kg"] / max(model.body_mass[bid], 1e-9)
            model.body_mass[bid] = wo["mass_kg"]
            model.body_inertia[bid] *= scale
    mujoco.mj_setConst(model, data)
    mujoco.mj_resetData(model, data)
    for o in scene["objects"]:
        n, wo = o["name"], world["objects"][o["name"]]
        if o.get("movable", True):
            adr = model.joint(n).qposadr[0]
            a = math.radians(wo["yaw_deg"])
            data.qpos[adr:adr + 7] = [wo["x"], wo["y"], rest_z(o), math.cos(a / 2), 0, 0, math.sin(a / 2)]
        obs[n] = (np.array([wo["x"] + cam["dx"], wo["y"] + cam["dy"], rest_z(o) + cam["dz"]]),
                  wo["yaw_deg"] + cam["dyaw_deg"])
    data.qpos[:5], data.qpos[5] = HOME, GRIP_OPEN
    data.ctrl[:5], data.ctrl[5] = HOME, GRIP_OPEN
    mujoco.mj_forward(model, data)
    return obs


# ---------------------------------------------------------------- planning
def plan(kin, scene, task, obs, theta=None) -> list[dict]:
    """Waypoints for the whole task from what the camera sees. theta = learned camera corrections."""
    th = {**THETA_DEFAULT, **(theta or {})}
    objs = objects(scene)
    wps = [(HOME, GRIP_OPEN, 0.3)]
    for step in task["steps"]:
        if step["type"] != "pick_place":
            raise ValueError(f"step type {step['type']} not supported yet (only pick_place)")
        o = objs[step["object"]]
        xyz, yaw = obs[o["name"]]
        aim = np.array([xyz[0] - th["dx"], xyz[1] - th["dy"], grasp_z(o)])
        above, grasp = kin.grasp_pose(aim, jaw_yaw(o, wrap90(th["yaw_gain"] * yaw + th["yaw_offset_deg"])))
        goal = step["goal"]
        surface = goal.get("surface_z", 0.0)  # > 0 when the goal is on top of another object (e.g. a tray)
        p_above, p_down = kin.grasp_pose([*goal["xy"], surface + grasp_z(o) + 0.008], jaw_yaw(o, goal.get("yaw_deg")),
                                         lift=0.06, local=hold_point(kin, o))
        wps += [(above, GRIP_OPEN, 0.5), (grasp, GRIP_OPEN, 0.6), (grasp, GRIP_CLOSED, 0.6),
                (above, GRIP_CLOSED, 0.6), (p_above, GRIP_CLOSED, 0.9), (p_down, GRIP_CLOSED, 0.6),
                (p_down, GRIP_RELEASE, 0.4), (p_above, GRIP_RELEASE, 0.5)]
    return [{"q": [round(float(v), 5) for v in q], "grip": float(g), "seconds": float(s)} for q, g, s in wps]


PHASES = ["start", "move over", "descend", "close", "lift", "carry", "lower", "release", "back off"]


def phase_name(i: int) -> str:
    return PHASES[0] if i == 0 else f"step {(i - 1) // 8 + 1}: {PHASES[(i - 1) % 8 + 1]}"


# ---------------------------------------------------------------- run one trial in MuJoCo
def pose5(model, data, name) -> list[float]:
    """[x, y, z, yaw_deg, tilt_deg]: yaw of the object's x axis, tilt of its z axis from vertical."""
    bid = model.body(name).id
    R = data.xmat[bid].reshape(3, 3)
    return [*(float(v) for v in data.xpos[bid]), math.degrees(math.atan2(R[1, 0], R[0, 0])),
            math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))]


def run_mujoco(model, data, scene, waypoints, trace_hz=30, on_step=None) -> tuple[dict, list[dict]]:
    """Run the waypoints. on_step() is called after every physics step; returning False stops early."""
    names = [o["name"] for o in scene["objects"]]
    meas = {n: {"init": pose5(model, data, n), "max_z": 0.0} for n in names}
    trace, k, every = [], 0, max(1, round(1 / (trace_hz * model.opt.timestep)))
    prev = np.array([*HOME, GRIP_OPEN])
    for i, wp in enumerate(waypoints):
        goal = np.array([*wp["q"], wp["grip"]])
        n = max(1, int(wp["seconds"] / model.opt.timestep))
        for j in range(n):
            s = (j + 1) / n
            s = 3 * s * s - 2 * s ** 3
            data.ctrl[:6] = prev + (goal - prev) * s
            mujoco.mj_step(model, data)
            for nm in names:
                meas[nm]["max_z"] = max(meas[nm]["max_z"], float(data.xpos[model.body(nm).id][2]))
            if k % every == 0:
                trace.append({"t": round(k * model.opt.timestep, 4), "wp": i,
                              "q": [round(float(v), 5) for v in data.qpos[:6]],
                              "target": [round(float(v), 5) for v in data.ctrl[:6]],
                              "objects": {nm: [round(v, 5) for v in pose5(model, data, nm)] for nm in names}})
            k += 1
            if on_step is not None and on_step() is False:
                break
        else:
            prev = goal
            continue
        break
    for nm in names:
        meas[nm]["final"] = pose5(model, data, nm)
    return meas, trace


# ---------------------------------------------------------------- checks (shared by MuJoCo and Isaac)
def default_checks(scene, task) -> list[dict]:
    objs, checks, used = objects(scene), [], set()
    for st in task["steps"]:
        o = objs[st["object"]]
        used.add(o["name"])
        tol = st.get("tolerance", {})
        checks.append({"type": "lifted", "object": o["name"], "min_z": rest_z(o) + 0.04})
        checks.append({"type": "at_pose", "object": o["name"], "xy": st["goal"]["xy"],
                       "yaw_deg": st["goal"].get("yaw_deg"), "pos_tol_m": tol.get("pos_m", 0.01),
                       "yaw_tol_deg": tol.get("yaw_deg", 15.0), "surface_z": st["goal"].get("surface_z", 0.0)})
    for o in scene["objects"]:
        if o.get("movable", True) and o["name"] not in used:
            checks.append({"type": "undisturbed", "object": o["name"], "tol_m": 0.01, "max_tilt_deg": 15.0})
    return checks


def evaluate(scene, task, meas) -> dict:
    """Every check gets a margin v (v >= 1 means it failed). score = max v: the hunter's 'how close to failing'."""
    objs = objects(scene)
    checks = task.get("checks") or default_checks(scene, task)
    result, margins = {}, {}
    for c in checks:
        o, m = objs[c["object"]], meas[c["object"]]
        x, y, z, yaw, tilt = m["final"]
        if c["type"] == "lifted":
            v = 1 + (c["min_z"] - m["max_z"]) / max(c["min_z"] - rest_z(o), 1e-6)
        elif c["type"] == "at_pose":
            on_table = z < c.get("surface_z", 0.0) + rest_z(o) + 0.005 and tilt < 10  # resting, not held
            v = math.hypot(x - c["xy"][0], y - c["xy"][1]) / c["pos_tol_m"]
            if c.get("yaw_deg") is not None and o["shape"] == "box":
                v = max(v, abs(wrap90(yaw - c["yaw_deg"])) / c["yaw_tol_deg"])
            v = v if on_table else max(v, 2.0)
        elif c["type"] == "undisturbed":
            x0, y0 = m["init"][0], m["init"][1]
            v = max(math.hypot(x - x0, y - y0) / c["tol_m"], tilt / c["max_tilt_deg"])
        elif c["type"] == "upright":
            v = tilt / c["max_tilt_deg"]
        else:
            raise ValueError(f"unknown check {c['type']}")
        key = f"{c['type']}:{c['object']}"
        result[key], margins[key] = bool(v < 1), round(float(v), 3)
    return {"checks": result, "margins": margins, "passed": all(result.values()),
            "score": max(margins.values()) if margins else 0.0}

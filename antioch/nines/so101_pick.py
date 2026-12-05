# /// script
# requires-python = ">=3.10"
# dependencies = ["mujoco>=3.2", "numpy", "matplotlib"]
# ///
"""
SO-101 bar-pick practice in MuJoCo, using the same arm as Saturday's Antioch asset.

Task: pick up a long bar (10-12.5 cm, think marker pen or test tube) lying at ANY angle and
place it in the green slot, within 8 mm and 12 degrees. The bar is longer than the gripper
opens, so the jaws must close ACROSS it: the wrist has to roll to match the bar. Where the
gripper grabs the bar decides where it lands. Every trial randomises the bar's position,
angle, length, thickness, mass and friction, and the camera is imperfect.

Needs MuJoCo Menagerie's SO-101 model (grasp-ready collision shapes):
  git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git
  cd mujoco_menagerie && git sparse-checkout set robotstudio_so101 && cd ..

  uv run so101_pick.py run --out runs/baseline                   # RUN + CAPTURE
  uv run so101_pick.py replay runs/baseline                      # FIND THE FAILURE (plot)
  uv run so101_pick.py view --run runs/baseline --only failed    # watch every failure in 3D
  # ...edit the Mine class...                                    # FIX
  uv run so101_pick.py run --policy mine --seed 1000 --out runs/v1    # RUN AGAIN, held-out seeds
  uv run so101_pick.py compare runs/baseline runs/v1

  Autocorrect (the robot tunes itself from its own pass/fail results):
  uv run so101_pick.py learn --out runs/learn --watch 3      # --watch: see it improve, live
  uv run so101_pick.py run --policy tuned --params runs/learn/best.json --seed 1000 --out runs/tuned

Rules: only edit the Mine class. The world section and the checks are "the world" and "the spec".
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import mujoco
import numpy as np

_MODEL_REL = Path("mujoco_menagerie/robotstudio_so101/so101.xml")
DEFAULT_MODEL = next((str(p) for p in (Path.cwd() / _MODEL_REL, Path(__file__).resolve().parent / _MODEL_REL,
                                       Path(__file__).resolve().parent.parent / _MODEL_REL) if p.exists()),
                     str(_MODEL_REL))
NOMINAL_XY = np.array([0.21, 0.02])   # where the bar was when the baseline grasp was taught (angle 0)
ROLL = 1.584                          # taught wrist roll
GOAL_XY = np.array([0.12, 0.17])      # the slot: where the bar must end up ...
GOAL_YAW_DEG = 45.0                   # ... and at what angle
LIFT_CHECK_Z = 0.05                   # "lifted":       bar centre got above 5 cm
PLACE_TOL_M = 0.008                   # "placed":       bar centre within 8 mm of the slot centre, on the table
PLACE_TOL_DEG = 12.0                  # "aligned":      bar within 12 degrees of the slot angle
LOG_EVERY = 4                         # 0.005 s physics -> log at 50 Hz

# Taught joint poses (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll)
TAUGHT_ABOVE = np.array([0.0, -0.275, 0.275, 1.52, ROLL])
TAUGHT_GRASP = np.array([0.0, 0.0, 0.4735, 1.177, ROLL])
GRIP_OPEN, GRIP_CLOSED, GRIP_RELEASE = 1.2, -0.17, 0.35

# The world. The robot does not know these; pretend you can't see them.
PLACEMENT_SD = np.array([0.010, 0.018])      # people put the bar "roughly on the mark", at any angle
CAMERA_ERROR = np.array([0.006, -0.009, 0])  # the camera's (unknown) position calibration error
CAMERA_YAW_ERROR_DEG = 8.0                   # ... and angle calibration error
CAMERA_NOISE, CAMERA_YAW_NOISE_DEG = 0.0015, 2.0


def wrap90(deg: float) -> float:
    """A bar looks the same rotated by 180 degrees: wrap an angle into [-90, 90)."""
    return (deg + 90.0) % 180.0 - 90.0


# ---------------------------------------------------------------- the world
def build_model(model_path: str) -> mujoco.MjModel:
    path = Path(model_path)
    if not path.exists():
        raise SystemExit(f"Can't find {path}. Clone MuJoCo Menagerie first (see the top of this file), "
                         f"or pass --model path/to/robotstudio_so101/so101.xml")
    spec = mujoco.MjSpec.from_file(str(path))
    wb = spec.worldbody
    wb.add_light(pos=[0, 0, 3.5], dir=[0, 0, -1])
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.25, 0.3, 0.35, 1])
    bar = wb.add_body(name="bar", pos=[*NOMINAL_XY, 0.008])
    bar.add_freejoint(name="bar")
    bar.add_geom(name="bar", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.055, 0.008, 0.008], mass=0.03,
                 rgba=[0.9, 0.3, 0.2, 1], friction=[1, 0.03, 0.003], condim=3,
                 contype=2, conaffinity=1, solref=[0.01, 1])
    a = math.radians(GOAL_YAW_DEG)
    wb.add_site(name="slot", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0625, 0.0105, 0.0004],
                pos=[*GOAL_XY, 0.0004], quat=[math.cos(a / 2), 0, 0, math.sin(a / 2)], rgba=[0.2, 0.9, 0.3, 0.35])
    wb.add_site(name="slot_centre", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[PLACE_TOL_M, 0.0006, 0],
                pos=[*GOAL_XY, 0.0006], rgba=[0.1, 0.6, 0.2, 0.8])
    wb.add_site(name="nominal", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.004, 0.0005, 0],
                pos=[*NOMINAL_XY, 0.0005], rgba=[0.2, 0.9, 0.3, 0.8])
    # visual-only markers: blue = where the camera thinks the bar is (and its angle), yellow = where it aims
    wb.add_site(name="camera_belief", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.03, 0.0015, 0.0015],
                pos=[0, 0, -1], rgba=[0.2, 0.4, 1.0, 0.7])
    wb.add_site(name="aim", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.004, 0, 0],
                pos=[0, 0, -1], rgba=[1.0, 0.85, 0.1, 0.9])
    return spec.compile()


def sample_world(seed: int) -> dict:
    """Draw one world from the realistic distribution. Same seed -> same world."""
    rng = np.random.default_rng(seed)
    xy = NOMINAL_XY + np.clip(rng.normal(0, PLACEMENT_SD), -3 * PLACEMENT_SD, 3 * PLACEMENT_SD)
    w = {
        "seed": seed,
        "bar_x": float(xy[0]),
        "bar_y": float(xy[1]),
        "bar_yaw_deg": float(rng.uniform(-90, 90)),
        "length_m": float(rng.uniform(0.10, 0.125)),
        "thick_m": float(rng.uniform(0.014, 0.018)),
        "mass_kg": float(rng.uniform(0.015, 0.06)),
        "friction": float(rng.uniform(0.4, 1.2)),
    }
    cam = CAMERA_ERROR + rng.normal(0, CAMERA_NOISE, 3)
    w.update(cam_err_x=float(cam[0]), cam_err_y=float(cam[1]), cam_err_z=float(cam[2]),
             cam_yaw_err_deg=float(CAMERA_YAW_ERROR_DEG + rng.normal(0, CAMERA_YAW_NOISE_DEG)))
    return w


def apply_world(model: mujoco.MjModel, data: mujoco.MjData, w: dict) -> dict:
    """Put the simulation into world `w` (bar pose, size, mass, friction) and work out what the camera sees."""
    gid, bid = model.geom("bar").id, model.body("bar").id
    L, t, mass = w["length_m"], w["thick_m"], w["mass_kg"]
    model.geom_size[gid] = [L / 2, t / 2, t / 2]
    model.geom_rbound[gid] = float(np.linalg.norm(model.geom_size[gid]))
    model.geom_aabb[gid][3:] = model.geom_size[gid]
    model.geom_friction[gid][0] = w["friction"]
    model.body_mass[bid] = mass
    model.body_inertia[bid] = [mass / 6 * t * t, mass / 12 * (L * L + t * t), mass / 12 * (L * L + t * t)]
    mujoco.mj_setConst(model, data)  # recompute derived quantities after changing mass/inertia
    mujoco.mj_resetData(model, data)
    data.qpos[:5] = TAUGHT_ABOVE
    data.qpos[5] = GRIP_OPEN
    adr = model.joint("bar").qposadr[0]
    yaw = math.radians(w["bar_yaw_deg"])
    data.qpos[adr:adr + 3] = [w["bar_x"], w["bar_y"], t / 2]
    data.qpos[adr + 3:adr + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    data.ctrl[:5], data.ctrl[5] = TAUGHT_ABOVE, GRIP_OPEN
    mujoco.mj_forward(model, data)
    w = dict(w)
    w["_camera"] = (np.array([w["bar_x"] + w["cam_err_x"], w["bar_y"] + w["cam_err_y"], t / 2 + w["cam_err_z"]]),
                    wrap90(w["bar_yaw_deg"] + w["cam_yaw_err_deg"]))
    return w


def randomise(model: mujoco.MjModel, data: mujoco.MjData, seed: int) -> dict:
    """Same seed -> same world, whatever the policy."""
    return apply_world(model, data, sample_world(seed))


# ---------------------------------------------------------------- helper: kinematics
class Kinematics:
    """kin.grasp_pose(xyz, yaw_deg) -> (above_q, grasp_q): put the grasp point at xyz with the jaws
    closing across a bar whose long axis points at yaw_deg (yaw_deg=None keeps the taught wrist roll).
    kin.jaw_deg(q) -> the direction the jaws close along, in degrees, for joint angles q.
    kin.place_above, kin.place_down -> taught joint poses for putting a held bar in the slot."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.m, self.d = model, mujoco.MjData(model)
        self.gb = model.body("gripper").id
        self.lo, self.hi = model.jnt_range[:5, 0], model.jnt_range[:5, 1]
        # Learn the gripper's own geometry from the taught grasp (object centred at NOMINAL_XY, 12.5 mm up)
        self.d.qpos[:5], self.d.qpos[5] = TAUGHT_GRASP, GRIP_OPEN
        mujoco.mj_kinematics(model, self.d)
        R, p = self.d.xmat[self.gb].reshape(3, 3), self.d.xpos[self.gb]
        self.grasp_local = R.T @ (np.array([*NOMINAL_XY, 0.0125]) - p)  # grasp point, in the gripper frame
        jaw = (self.d.geom_xpos[model.geom("moving_jaw_sph_tip1").id]
               - self.d.geom_xpos[model.geom("fixed_jaw_sph_tip1").id])
        jaw[2] = 0
        self.jaw_local = R.T @ (jaw / np.linalg.norm(jaw))              # closing direction, gripper frame
        self.down_local = R.T @ np.array([0.0, 0.0, -1.0])             # approach direction, gripper frame
        self.hold_local = self._calibrate_hold()                         # where a held bar sits, gripper frame
        # taught place: held bar over the slot centre, along the slot's angle
        self.place_above, self.place_down = self.grasp_pose([*GOAL_XY, 0.016], GOAL_YAW_DEG, lift=0.06,
                                                            local=self.hold_local)

    def _calibrate_hold(self) -> np.ndarray:
        """Grab a standard bar once (on the mark, angle 0) and measure where it ends up in the hand:
        the moving jaw pushes it against the fixed jaw, so it is not where the open gripper aimed."""
        m, d = self.m, mujoco.MjData(self.m)
        gid, bid, adr = m.geom("bar").id, m.body("bar").id, m.joint("bar").qposadr[0]
        m.geom_size[gid], m.body_mass[bid], m.geom_friction[gid][0] = [0.055, 0.008, 0.008], 0.03, 1.0
        mujoco.mj_setConst(m, d)
        above, grasp = self.grasp_pose([*NOMINAL_XY, 0.008], 0.0)
        mujoco.mj_resetData(m, d)
        d.qpos[:5], d.qpos[5] = above, GRIP_OPEN
        d.qpos[adr:adr + 7] = [*NOMINAL_XY, 0.008, 1, 0, 0, 0]
        for q0, q1, g0, g1 in ((above, grasp, GRIP_OPEN, GRIP_OPEN), (grasp, grasp, GRIP_OPEN, GRIP_CLOSED)):
            n = int(0.6 / m.opt.timestep)
            for i in range(n):
                f = (i + 1) / n
                d.ctrl[:5], d.ctrl[5] = q0 + (q1 - q0) * f, g0 + (g1 - g0) * f
                mujoco.mj_step(m, d)
        R, p = d.xmat[self.gb].reshape(3, 3), d.xpos[self.gb]
        return R.T @ (d.qpos[adr:adr + 3] - p)

    def _fk(self, q5):
        self.d.qpos[:5] = q5
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.xmat[self.gb].reshape(3, 3), self.d.xpos[self.gb]

    def grasp_point(self, q5) -> np.ndarray:
        R, p = self._fk(q5)
        return p + R @ self.grasp_local

    def jaw_deg(self, q5) -> float:
        R, _ = self._fk(q5)
        v = R @ self.jaw_local
        return math.degrees(math.atan2(v[1], v[0]))

    def ik(self, target, roll=ROLL, q_init=TAUGHT_GRASP, iters=200, local=None) -> np.ndarray:
        """Joint angles that put the grasp point (or `local`, a point in the gripper frame) at `target`,
        pointing down, with the given wrist roll."""
        local = self.grasp_local if local is None else local
        q = np.array(q_init, dtype=float)
        q[4] = roll
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        for _ in range(iters):
            R, p = self._fk(q)
            mujoco.mj_comPos(self.m, self.d)
            point = p + R @ local
            mujoco.mj_jac(self.m, self.d, jacp, jacr, point, self.gb)
            e = np.concatenate([np.asarray(target) - point, 0.1 * np.cross(R @ self.down_local, [0, 0, -1])])
            if np.linalg.norm(e[:3]) < 2e-4 and np.linalg.norm(e[3:]) < 2e-4:
                break
            J = np.vstack([jacp[:, :4], 0.1 * jacr[:, :4]])
            q[:4] = np.clip(q[:4] + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e),
                            self.lo[:4], self.hi[:4])
        return q

    def grasp_pose(self, xyz, yaw_deg=None, lift=0.065, local=None) -> tuple[np.ndarray, np.ndarray]:
        xyz = np.asarray(xyz, dtype=float)
        roll = ROLL
        grasp = self.ik(xyz, roll, local=local)
        if yaw_deg is not None:
            for _ in range(3):  # roll until the jaws close across the bar (perpendicular to its long axis)
                roll += math.radians(wrap90(yaw_deg + 90.0 - self.jaw_deg(grasp)))
                if roll > self.hi[4]:
                    roll -= math.pi
                if roll < self.lo[4]:
                    roll += math.pi
                grasp = self.ik(xyz, roll, grasp, local=local)
        above = self.ik(xyz + [0, 0, lift], roll, grasp, local=local)
        return above, grasp


# ---------------------------------------------------------------- policies
class Policy:
    """A policy turns an observation into waypoints: (5 arm joint targets, gripper target, seconds)."""

    def __init__(self, kin: Kinematics) -> None:
        self.kin = kin  # available to you: self.kin.grasp_pose(xyz, yaw_deg), self.kin.jaw_deg(q)

    def plan(self, obs: dict) -> list[tuple[np.ndarray, float, float]]:
        raise NotImplementedError


def pick_and_place(above, grasp, place_above, place_down) -> list:
    return [
        (TAUGHT_ABOVE, GRIP_OPEN, 0.3),        # settle
        (above, GRIP_OPEN, 0.5),               # move over the bar
        (grasp, GRIP_OPEN, 0.6),               # descend
        (grasp, GRIP_CLOSED, 0.6),             # close
        (above, GRIP_CLOSED, 0.6),             # lift
        (place_above, GRIP_CLOSED, 0.9),       # carry to the slot
        (place_down, GRIP_CLOSED, 0.6),        # lower to just above the table
        (place_down, GRIP_RELEASE, 0.4),       # release (open a little, so the jaw doesn't hit the table)
        (place_above, GRIP_RELEASE, 0.5),      # back off straight up
    ]


class Baseline(Policy):
    """Teach-and-repeat: replays a grasp taught once, with the bar on the mark at angle 0.
    This is the robot as it ships. Don't edit it: it's your 'before'."""

    def plan(self, obs):
        return pick_and_place(TAUGHT_ABOVE, TAUGHT_GRASP, self.kin.place_above, self.kin.place_down)


class Mine(Policy):
    """YOUR FIX GOES HERE. Starts as a copy of Baseline.

    obs["bar_pos"]     camera's estimate of the bar centre (x, y, z), metres
    obs["bar_yaw_deg"] camera's estimate of the bar's long-axis angle, degrees in [-90, 90)
    obs["q"]           current joint angles (5 arm joints + gripper), radians

    Workflow: run baseline -> failure table + overview.png -> view the failures ->
    ONE hypothesis -> change ONE thing -> rerun on held-out seeds -> compare.
    """

    def plan(self, obs):
        return pick_and_place(TAUGHT_ABOVE, TAUGHT_GRASP, self.kin.place_above, self.kin.place_down)


class Tuned(Policy):
    """Camera-guided grasp with learned corrections theta = (dx, dy, k, b):
    aim at bar_pos - (dx, dy), and match the wrist to k * bar_yaw + b. `learn` finds theta."""

    NAMES = ("dx_m", "dy_m", "yaw_gain", "yaw_offset_deg")

    def __init__(self, kin: Kinematics, theta=(0.0, 0.0, 0.0, 0.0)) -> None:
        super().__init__(kin)
        self.theta = np.asarray(theta, dtype=float)

    def aim(self, obs) -> np.ndarray:
        return obs["bar_pos"] - [self.theta[0], self.theta[1], 0.0]

    def plan(self, obs):
        yaw = wrap90(self.theta[2] * obs["bar_yaw_deg"] + self.theta[3])
        return pick_and_place(*self.kin.grasp_pose(self.aim(obs), yaw), self.kin.place_above, self.kin.place_down)


POLICIES = {"baseline": Baseline, "mine": Mine, "tuned": Tuned}


def make_policy(name: str, kin: Kinematics, params: str | None = None) -> Policy:
    if name == "tuned":
        return Tuned(kin, json.loads(Path(params).read_text())["theta"]) if params else Tuned(kin)
    return POLICIES[name](kin)


# ---------------------------------------------------------------- one trial (RUN + CAPTURE)
def bar_tilt_deg(model, data) -> float:
    R = data.xmat[model.body("bar").id].reshape(3, 3)
    return math.degrees(math.asin(min(1.0, abs(R[2, 0]))))


def bar_yaw_deg(model, data) -> float:
    R = data.xmat[model.body("bar").id].reshape(3, 3)
    return wrap90(math.degrees(math.atan2(R[1, 0], R[0, 0])))


def rollout(model, data, policy: Policy, w: dict, on_step=None) -> list[list[float]]:
    adr = model.joint("bar").qposadr[0]
    cam_xyz, cam_yaw = w["_camera"]
    obs = {"bar_pos": cam_xyz.copy(), "bar_yaw_deg": float(cam_yaw), "q": data.qpos[:6].copy()}
    # markers for the viewer
    model.site_pos[model.site("camera_belief").id] = cam_xyz + [0, 0, 0.02]
    a = math.radians(cam_yaw)
    model.site_quat[model.site("camera_belief").id] = [math.cos(a / 2), 0, 0, math.sin(a / 2)]
    aim = policy.aim(obs) + [0, 0, 0.02] if hasattr(policy, "aim") else np.array([0, 0, -1.0])
    model.site_pos[model.site("aim").id] = aim
    w["obs_xy"] = cam_xyz[:2].round(4).tolist()
    w["obs_yaw_deg"] = round(float(cam_yaw), 1)
    waypoints = policy.plan(obs)

    kin_gp = model.body("gripper").id
    rows, k = [], 0
    w["at_close"] = None
    w["_max_z"] = 0.0
    q_prev, g_prev = data.ctrl[:5].copy(), float(data.ctrl[5])
    for q_goal, g_goal, seconds in waypoints:
        n = max(int(seconds / model.opt.timestep), 1)
        for i in range(n):
            s = (i + 1) / n
            s = 3 * s * s - 2 * s ** 3  # smoothstep
            data.ctrl[:5] = q_prev + (np.asarray(q_goal) - q_prev) * s
            data.ctrl[5] = g_prev + (g_goal - g_prev) * s
            mujoco.mj_step(model, data)
            if w["at_close"] is None and data.ctrl[5] < GRIP_OPEN - 0.05:
                R = data.xmat[kin_gp].reshape(3, 3)
                gp = data.xpos[kin_gp] + R @ policy.kin.grasp_local
                jaw = R @ policy.kin.jaw_local
                axis = data.xmat[model.body("bar").id].reshape(3, 3)[:2, 0]
                axis = axis / max(np.linalg.norm(axis), 1e-9)
                w["at_close"] = {
                    "bar_minus_grasp_point_mm": ((data.qpos[adr:adr + 2] - gp[:2]) * 1000).round(1).tolist(),
                    "along_bar_mm": round(float(abs((data.qpos[adr:adr + 2] - gp[:2]) @ axis)) * 1000, 1),
                    "jaw_vs_bar_deg": round(wrap90(math.degrees(math.atan2(jaw[1], jaw[0]))
                                                   - bar_yaw_deg(model, data) - 90.0), 1),
                }
            w["_max_z"] = max(w["_max_z"], float(data.qpos[adr + 2]))
            if k % LOG_EVERY == 0:
                gp = data.xpos[kin_gp] + data.xmat[kin_gp].reshape(3, 3) @ policy.kin.grasp_local
                rows.append([data.time, *data.qpos[:6], *data.ctrl[:6], *data.qpos[adr:adr + 3], *gp,
                             bar_tilt_deg(model, data), bar_yaw_deg(model, data)])
            k += 1
            if on_step is not None and not on_step():
                return rows
        q_prev, g_prev = np.asarray(q_goal, dtype=float), float(g_goal)
    return rows


def evaluate(model, data, w: dict, kin: Kinematics) -> dict:
    adr = model.joint("bar").qposadr[0]
    bar = data.qpos[adr:adr + 3]
    R = data.xmat[kin.gb].reshape(3, 3)
    gp = data.xpos[kin.gb] + R @ kin.grasp_local
    s = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in w.items() if not k.startswith("_")}
    s.update({
        "offset_x": round(w["bar_x"] - NOMINAL_XY[0], 4),
        "offset_y": round(w["bar_y"] - NOMINAL_XY[1], 4),
        "max_bar_z": round(w["_max_z"], 4),
        "place_error_mm": round(float(np.linalg.norm(bar[:2] - GOAL_XY)) * 1000, 1),
        "place_angle_error_deg": round(abs(wrap90(bar_yaw_deg(model, data) - GOAL_YAW_DEG)), 1),
        "final_bar_z": round(float(bar[2]), 4),
        "final_bar_to_grasp_m": round(float(np.linalg.norm(bar - gp)), 4),
    })
    on_table = s["final_bar_z"] < w["thick_m"] / 2 + 0.005 and bar_tilt_deg(model, data) < 10
    s["checks"] = {
        "lifted": s["max_bar_z"] > LIFT_CHECK_Z,
        "placed": on_table and s["place_error_mm"] < PLACE_TOL_M * 1000,
        "aligned": on_table and s["place_angle_error_deg"] < PLACE_TOL_DEG,
    }
    s["passed"] = all(s["checks"].values())
    return s


CSV_HEADER = ["t", "q_pan", "q_lift", "q_elbow", "q_wflex", "q_wroll", "q_grip",
              "c_pan", "c_lift", "c_elbow", "c_wflex", "c_wroll", "c_grip",
              "bar_x", "bar_y", "bar_z", "grasp_x", "grasp_y", "grasp_z", "tilt_deg", "yaw_deg"]


def cmd_run(args) -> None:
    model = build_model(args.model)
    data = mujoco.MjData(model)
    kin = Kinematics(model)
    policy = make_policy(args.policy, kin, args.params)
    out = Path(args.out)
    (out / "trials").mkdir(parents=True, exist_ok=True)
    results = []
    for i in range(args.trials):
        seed = args.seed + i
        w = randomise(model, data, seed)
        rows = rollout(model, data, policy, w)
        s = {"trial": i, "seed": seed, **evaluate(model, data, w, kin)}
        results.append(s)
        with open(out / "trials" / f"trial_{i:04d}.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(CSV_HEADER)
            wr.writerows([[round(float(v), 5) for v in row] for row in rows])
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{args.trials} trials...")
    with open(out / "summary.jsonl", "w") as f:
        for s in results:
            f.write(json.dumps(s) + "\n")
    (out / "meta.json").write_text(json.dumps({k: v for k, v in vars(args).items() if k != "func"}, indent=2))
    report(out, results, args.policy)


# ---------------------------------------------------------------- FIND THE FAILURE
def load(out: Path) -> list[dict]:
    return [json.loads(line) for line in open(out / "summary.jsonl")]


def stats(results):
    n = len(results)
    p = sum(s["passed"] for s in results) / n
    return p, math.sqrt(max(p * (1 - p), 1e-12) / n)


def rate_line(results, key, bins, label) -> str:
    parts = []
    for name, lo, hi in bins:
        g = [s for s in results if lo <= key(s) < hi]
        if g:
            parts.append(f"{name}: {sum(not s['passed'] for s in g) / len(g):4.0%} (n={len(g)})")
    return f"  {label:<22}" + "   ".join(parts)


def report(out: Path, results: list[dict], policy: str) -> None:
    n = len(results)
    p, se = stats(results)
    fails = [s for s in results if not s["passed"]]
    print(f"\n=== {out}  (policy={policy}, {n} trials) ===")
    print(f"Success: {n - len(fails)}/{n} = {p:.1%} +/- {se:.1%} (SE)"
          f"   95% CI [{max(p - 1.96 * se, 0):.1%}, {min(p + 1.96 * se, 1):.1%}]")
    if fails:
        print("Failed checks: " + "   ".join(
            f"{c}: {sum(not s['checks'][c] for s in results)}" for c in results[0]["checks"]))
        print("Failure rate by ...")
        print(rate_line(results, lambda s: abs(s["bar_yaw_deg"]),
                        [("<20 deg", 0, 20), ("20-45", 20, 45), ("45-70", 45, 70), (">70", 70, 99)], "bar angle |yaw|"))
        print(rate_line(results, lambda s: math.hypot(s["offset_x"], s["offset_y"]),
                        [("<1 cm", 0, 0.01), ("1-2 cm", 0.01, 0.02), (">2 cm", 0.02, 9)], "distance off the mark"))
        print(rate_line(results, lambda s: s["friction"],
                        [("<0.65", 0, 0.65), ("0.65-0.9", 0.65, 0.9), (">0.9", 0.9, 9)], "friction"))
        print(rate_line(results, lambda s: s["mass_kg"],
                        [("<30 g", 0, 0.03), ("30-45 g", 0.03, 0.045), (">45 g", 0.045, 9)], "mass"))
        print(rate_line(results, lambda s: s["length_m"],
                        [("<10.8 cm", 0, 0.108), ("10.8-11.7", 0.108, 0.117), (">11.7 cm", 0.117, 9)], "bar length"))
        print(rate_line(results, lambda s: s["bar_yaw_deg"] % 180,
                        [("0-45 deg", 0, 45), ("45-90", 45, 90), ("90-135", 90, 135), ("135-180", 135, 180)],
                        "bar angle (0-180)"))
        for name, g in (("passed", [s for s in results if s["passed"]]), ("failed", fails)):
            c = [s["at_close"] for s in g if s.get("at_close")]
            if c:
                v = np.array([x["bar_minus_grasp_point_mm"] for x in c])
                a = np.array([x["jaw_vs_bar_deg"] for x in c])
                al = np.array([x["along_bar_mm"] for x in c])
                pe = np.array([x["place_error_mm"] for x in g])
                print(f"  {name:>6}: at close, bar centre - grasp point x {v[:, 0].mean():+5.1f} +/- {v[:, 0].std():4.1f} mm,"
                      f" y {v[:, 1].mean():+5.1f} +/- {v[:, 1].std():4.1f} mm, along the bar {al.mean():4.1f} mm;"
                      f"  jaw vs across-bar {a.mean():+5.1f} +/- {a.std():4.1f} deg;  place error {np.median(pe):.0f} mm (median)")
        print("Some failures: " + ", ".join(f"#{s['trial']} (seed {s['seed']})" for s in fails[:6]))
    plot_overview(out, results)
    print(f"Wrote {out}/summary.jsonl, {out}/overview.png, {out}/trials/*.csv\n")


def plot_overview(out: Path, results: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    for passed, c, lab in [(True, "tab:green", "pass"), (False, "tab:red", "fail")]:
        g = [s for s in results if s["passed"] == passed]
        ax[0].scatter([s["bar_x"] for s in g], [s["bar_y"] for s in g], c=c, alpha=0.6, label=lab)
        ax[1].hist([s["bar_yaw_deg"] for s in g], bins=np.linspace(-90, 90, 19), color=c, alpha=0.6, label=lab)
        ax[2].scatter([s["friction"] for s in g], [s["mass_kg"] * 1000 for s in g], c=c, alpha=0.6, label=lab)
    ax[0].plot(*NOMINAL_XY, "k*", ms=15, label="taught position")
    ax[0].set(aspect="equal", xlabel="bar x (m)", ylabel="bar y (m)", title="Where the bar was (top view)")
    ax[1].set(xlabel="bar angle (deg)", ylabel="trials", title="Bar angle")
    ax[2].set(xlabel="friction coefficient", ylabel="bar mass (g)", title="Bar physics")
    for a in ax:
        a.legend()
    fig.tight_layout()
    fig.savefig(out / "overview.png", dpi=110)
    plt.close(fig)


def cmd_replay(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.run)
    results = load(out)
    fails = [s for s in results if not s["passed"]] or results
    s = results[args.trial] if args.trial is not None else fails[len(fails) // 2]
    with open(out / "trials" / f"trial_{s['trial']:04d}.csv") as f:
        r = list(csv.DictReader(f))
    col = lambda k: np.array([float(row[k]) for row in r])  # noqa: E731
    t = col("t")
    fig, ax = plt.subplots(4, 1, figsize=(9, 11), sharex=True)
    ax[0].plot(t, col("bar_z") * 100, label="bar centre z")
    ax[0].plot(t, col("grasp_z") * 100, label="grasp point z")
    ax[0].axhline(LIFT_CHECK_Z * 100, color="red", ls="--", label="lift check")
    ax[0].set(ylabel="height (cm)", title=f"Trial #{s['trial']} (seed {s['seed']})  checks {s['checks']}\n"
                                          f"placed {s['place_error_mm']} mm / {s['place_angle_error_deg']} deg off")
    ax[0].legend(fontsize=8)
    ax[1].plot(t, (col("bar_x") - col("grasp_x")) * 100, label="bar - grasp point, x")
    ax[1].plot(t, (col("bar_y") - col("grasp_y")) * 100, label="bar - grasp point, y")
    ax[1].set(ylabel="offset (cm)")
    ax[1].legend(fontsize=8)
    ax[2].plot(t, col("tilt_deg"), label="bar tilt")
    ax[2].set(ylabel="tilt (deg)")
    ax[2].legend(fontsize=8)
    ax[3].plot(t, col("q_grip"), label="gripper measured")
    ax[3].plot(t, col("c_grip"), "--", label="gripper commanded")
    ax[3].plot(t, col("q_wroll"), label="wrist roll")
    ax[3].set(ylabel="rad", xlabel="time (s)")
    ax[3].legend(fontsize=8)
    fig.tight_layout()
    path = out / f"replay_trial_{s['trial']:04d}.png"
    fig.savefig(path, dpi=110)
    print(json.dumps(s, indent=2))
    print(f"Wrote {path}   (watch it: uv run so101_pick.py view --seed {s['seed']})")


# ---------------------------------------------------------------- watching
def open_viewer(model, data):
    import mujoco.viewer

    v = mujoco.viewer.launch_passive(model, data)
    v.cam.lookat[:] = [0.2, 0.0, 0.05]
    v.cam.distance, v.cam.azimuth, v.cam.elevation = 0.6, 135.0, -35.0
    return v


def play(v, model, data, policy, kin, seed: int, speed: float) -> dict | None:
    """Run one trial in the viewer at `speed` x real time. Returns its result, or None if the window closed."""
    import time

    w = randomise(model, data, seed)
    start = time.perf_counter()

    def tick():
        lag = data.time - (time.perf_counter() - start) * speed
        if lag > 0:
            time.sleep(lag / speed)
        if int(data.time / model.opt.timestep) % 8 == 0:
            v.sync()
        return v.is_running()

    rollout(model, data, policy, w, on_step=tick)
    return evaluate(model, data, w, kin) if v.is_running() else None


def linger(v, seconds: float) -> None:
    import time

    t0 = time.perf_counter()
    while v.is_running() and time.perf_counter() - t0 < seconds:
        v.sync()
        time.sleep(1 / 60)


def describe(s: dict) -> str:
    failed = [c for c, ok in s["checks"].items() if not ok]
    return (f"{'PASS' if s['passed'] else 'FAIL ' + '+'.join(failed):<18} bar angle {s['bar_yaw_deg']:+4.0f} deg, "
            f"off mark ({s['offset_x'] * 100:+.1f}, {s['offset_y'] * 100:+.1f}) cm, "
            f"placed {s['place_error_mm']:.0f} mm / {s['place_angle_error_deg']:.0f} deg off, "
            f"friction {s['friction']:.2f}, {s['mass_kg'] * 1000:.0f} g")


def cmd_view(args) -> None:
    """Watch trials live in MuJoCo's 3D viewer. Close the window to stop."""
    import itertools

    if args.run:
        results = load(Path(args.run))
        if args.only != "all":
            results = [s for s in results if s["passed"] == (args.only == "passed")]
        seeds = [s["seed"] for s in results]
        if not seeds:
            raise SystemExit(f"No {args.only} trials in {args.run}")
    else:
        seeds = list(range(args.seed, args.seed + args.trials))
    model = build_model(args.model)
    data = mujoco.MjData(model)
    kin = Kinematics(model)
    policy = make_policy(args.policy, kin, args.params)
    print(f"policy={args.policy}, {len(seeds)} trial(s), speed x{args.speed}. Close the window to stop.")
    print("  red = bar, blue = where the camera thinks it is (and its angle), yellow dot = where a tuned policy aims,"
          " green = the slot (dark disc = 8 mm tolerance)")
    passed = played = 0
    with open_viewer(model, data) as v:
        for seed in itertools.cycle(seeds):
            s = play(v, model, data, policy, kin, seed, args.speed)
            if s is None:
                break
            played += 1
            passed += s["passed"]
            print(f"  seed {seed:>6}: {describe(s)}   [{passed}/{played} passed]")
            linger(v, args.pause)


# ---------------------------------------------------------------- AUTOCORRECT: learn from its own runs
def cmd_learn(args) -> None:
    """Cross-entropy method: try candidate corrections, keep the best, refit, repeat. Pass/fail only."""
    model = build_model(args.model)
    data = mujoco.MjData(model)
    kin = Kinematics(model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    mean = np.zeros(4)                                     # dx, dy, yaw gain, yaw offset: knows nothing yet
    std = np.array([0.008, 0.008, 0.6, 15.0])
    floor = np.array([0.001, 0.001, 0.05, 1.5])            # keep exploring a little
    n_elite = max(2, int(args.population * args.elite_frac))
    history = []

    def score(theta, seeds):
        policy, ok, partial = Tuned(kin, theta), 0, 0.0
        for seed in seeds:
            w = randomise(model, data, seed)
            rollout(model, data, policy, w)
            s = evaluate(model, data, w, kin)
            ok += s["passed"]
            partial += sum(s["checks"].values()) / len(s["checks"])
        return ok / len(seeds), partial / len(seeds)

    print(f"learning theta = (dx, dy, yaw gain, yaw offset): {args.rounds} rounds x {args.population} "
          f"candidates x {args.trials} trials (each round takes a little while)")
    v = None
    if args.watch:
        # a separate copy of the world for the window, so watching never disturbs the learning
        vm = build_model(args.model)
        vd = mujoco.MjData(vm)
        vkin = Kinematics(vm)
        showcase, seed = [], args.seed + 500_000
        while len(showcase) < args.watch and seed < args.seed + 502_000:  # bars it misses before learning
            w = randomise(vm, vd, seed)
            rollout(vm, vd, Tuned(vkin), w)
            if not evaluate(vm, vd, w, vkin)["passed"]:
                showcase.append(seed)
            seed += 1
        v = open_viewer(vm, vd)
        print(f"watching {len(showcase)} hard bars (seeds {showcase}) after every round. "
              "Blue = camera's guess, yellow dot = where it aims.")

    def watch(label):
        if v is None or not v.is_running():
            return
        marks = []
        for sd in showcase:
            res = play(v, vm, vd, Tuned(vkin, mean), vkin, sd, args.watch_speed)
            if res is None:
                return
            marks.append("PASS" if res["passed"] else "FAIL")
            linger(v, 0.5)
        print(f"    [watch] {label}: " + "  ".join(f"seed {sd} {m}" for sd, m in zip(showcase, marks)))

    watch("before learning")
    for r in range(args.rounds):
        seeds = range(args.seed + 10_000 * (r + 1), args.seed + 10_000 * (r + 1) + args.trials)  # fresh worlds
        cands = [mean.copy()] + [mean + std * rng.standard_normal(4) for _ in range(args.population - 1)]
        scored = []
        for th in cands:
            p, part = score(th, seeds)
            scored.append((p + 0.2 * part, p, th))  # full passes first; partial credit breaks ties
        p_mean = scored[0][1]
        scored.sort(key=lambda x: -x[0])
        elites = np.array([th for _, _, th in scored[:n_elite]])
        mean, std = elites.mean(0), np.maximum(elites.std(0), floor)
        history.append({"round": r + 1, "success_at_mean": p_mean, "best_success": scored[0][1],
                        "theta": mean.round(5).tolist()})
        print(f"  round {r + 1}: success at current theta {p_mean:5.1%}, best candidate {scored[0][1]:5.1%}  ->  "
              f"dx {mean[0] * 1000:+.1f} mm, dy {mean[1] * 1000:+.1f} mm, "
              f"yaw gain {mean[2]:+.2f}, yaw offset {mean[3]:+.1f} deg")
        watch(f"after round {r + 1}")
    (out / "best.json").write_text(json.dumps({"theta": mean.round(5).tolist(), "names": Tuned.NAMES,
                                               "history": history}, indent=2))
    plot_learning(out, history)
    print(f"Wrote {out}/best.json and {out}/learning_curve.png")
    print(f"Now check it on held-out worlds:\n  uv run so101_pick.py run --policy tuned --params {out}/best.json "
          f"--seed 1000 --out runs/tuned")
    if v is not None:
        print("Close the window to finish.")
        while v.is_running():
            watch("final")
        v.close()


def plot_learning(out: Path, history: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = [h["round"] for h in history]
    th = np.array([h["theta"] for h in history])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(r, [h["success_at_mean"] * 100 for h in history], "o-", label="current theta")
    ax[0].plot(r, [h["best_success"] * 100 for h in history], "s--", alpha=0.6, label="best candidate")
    ax[0].set(xlabel="round", ylabel="success (%)", title="Learning curve (noisy: trust held-out runs)")
    ax[0].legend()
    ax[1].plot(r, th[:, 0] * 1000, "o-", label="dx (mm)")
    ax[1].plot(r, th[:, 1] * 1000, "o-", label="dy (mm)")
    ax[1].plot(r, th[:, 3], "o-", label="yaw offset (deg)")
    ax[1].set(xlabel="round", title="Learned corrections")
    ax[1].legend()
    ax[2].plot(r, th[:, 2], "o-", color="tab:purple")
    ax[2].axhline(1.0, color="grey", ls=":")
    ax[2].set(xlabel="round", ylabel="gain", title="Wrist follows bar angle (yaw gain)")
    fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- RUN AGAIN: did it fail less?
def cmd_compare(args) -> None:
    a, b = load(Path(args.before)), load(Path(args.after))
    (pa, sa), (pb, sb) = stats(a), stats(b)
    diff, sd = pb - pa, math.sqrt(sa ** 2 + sb ** 2)
    nines = lambda p: -math.log10(max(1 - p, 1e-6))  # noqa: E731
    print(f"before: {pa:.1%} +/- {sa:.1%}   ({nines(pa):.2f} nines)")
    print(f"after:  {pb:.1%} +/- {sb:.1%}   ({nines(pb):.2f} nines)")
    print(f"change: {diff:+.1%} +/- {sd:.1%}   z = {diff / sd if sd else float('inf'):.1f}"
          "   (|z| > 2 means it's probably real, not luck)")
    if pb < 1:
        print(f"failures cut by {(1 - pa) / (1 - pb):.1f}x")
    if {s["seed"] for s in a} & {s["seed"] for s in b}:
        print("warning: the runs share seeds. Evaluate fixes on held-out seeds (--seed 1000).")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run many trials and log them")
    r.add_argument("--policy", choices=POLICIES, default="baseline")
    r.add_argument("--trials", type=int, default=200)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", required=True)
    r.add_argument("--params", help="best.json from `learn` (for --policy tuned)")
    r.add_argument("--model", default=DEFAULT_MODEL)
    r.set_defaults(func=cmd_run)
    rp = sub.add_parser("replay", help="plot one logged trial")
    rp.add_argument("run")
    rp.add_argument("--trial", type=int, help="trial index (default: a typical failure)")
    rp.set_defaults(func=cmd_replay)
    v = sub.add_parser("view", help="watch trials live in 3D")
    v.add_argument("--seed", type=int, default=0, help="first seed to play")
    v.add_argument("--trials", type=int, default=1, help="play this many seeds in a row, then loop")
    v.add_argument("--run", help="instead, play the seeds from this run folder ...")
    v.add_argument("--only", choices=["all", "failed", "passed"], default="all", help="... filtered like this")
    v.add_argument("--pause", type=float, default=1.0, help="seconds to pause between trials")
    v.add_argument("--policy", choices=POLICIES, default="baseline")
    v.add_argument("--params", help="best.json from `learn` (for --policy tuned)")
    v.add_argument("--speed", type=float, default=0.5)
    v.add_argument("--model", default=DEFAULT_MODEL)
    v.set_defaults(func=cmd_view)
    lr = sub.add_parser("learn", help="autocorrect: learn corrections from the robot's own pass/fail runs")
    lr.add_argument("--rounds", type=int, default=8)
    lr.add_argument("--population", type=int, default=16, help="candidates per round")
    lr.add_argument("--trials", type=int, default=24, help="trials per candidate")
    lr.add_argument("--elite-frac", type=float, default=0.25)
    lr.add_argument("--seed", type=int, default=0)
    lr.add_argument("--out", default="runs/learn")
    lr.add_argument("--watch", type=int, default=0, metavar="N",
                    help="open a 3D window and replay N hard bars after every round")
    lr.add_argument("--watch-speed", type=float, default=1.0, help="playback speed for --watch")
    lr.add_argument("--model", default=DEFAULT_MODEL)
    lr.set_defaults(func=cmd_learn)
    c = sub.add_parser("compare", help="before vs after, with error bars")
    c.add_argument("before")
    c.add_argument("after")
    c.set_defaults(func=cmd_compare)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

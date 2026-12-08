"""Put a robot into the reconstructed scene, with onboard cameras.

Robots come from MuJoCo Menagerie and are described by a `RobotDef`, so adding one is data, not code:

- `google_robot` (default): Google's mobile manipulator (Everyday Robots, the RT-1 / RT-2 robot). Its
  base is parked on the floor beside the work surface; it has a 7-joint arm (torso yaw first), a
  two-finger gripper and a head camera, as on the real robot. We add a wrist camera too.
- `panda`: Franka Panda on a pedestal at the table edge, with a wrist camera and a mast head camera.

Placement is automatic: candidate parking poses along every edge of the work surface are scored by how
many graspable objects are within reach of the shoulder, and rejected if the base would hit an obstacle.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from realsim.geometry import yaw_quat
from realsim.scene.spec import SceneSpec

MENAGERIE_URL = "https://github.com/google-deepmind/mujoco_menagerie.git"


@dataclass
class GripperDrive:
    open: float
    closed: float
    actuator: str | None = None     # by actuator name (e.g. Panda's tendon drive) ...
    joint: str | None = None        # ... or by the joint it drives (Menagerie often leaves actuators unnamed)


@dataclass
class CameraMount:
    body: str                       # body in the robot model ("" = the robot's root frame)
    pos: tuple                      # in that body's frame
    look: tuple | None = None       # viewing direction in the body frame (wrist cameras)
    look_at_table: bool = False     # aim at the work surface (head cameras)
    fovy: float = 60.0


@dataclass
class RobotDef:
    name: str
    xml: str                        # path inside Menagerie
    base_body: str
    mount: str                      # "pedestal": arm base at table height; "floor": mobile base on the floor
    tcp_body: str
    tcp_offset: tuple               # fingertip midpoint in tcp_body's frame (+z = approach direction)
    arm_joints: list[str]
    gripper: list[GripperDrive]
    finger_bodies: tuple            # for reporting the finger gap
    home: list[float]
    reach: float                    # comfortable horizontal grasp radius from the shoulder
    shoulder: tuple                 # shoulder position in the base frame
    standoff: float                 # base origin distance from the table edge
    max_opening: float
    cameras: dict[str, CameraMount] = field(default_factory=dict)
    tune: Callable | None = None    # edits the robot MjSpec before attaching (e.g. gripper force)
    footprint: float = 0.2          # base radius for obstacle checks
    ready_tcp: tuple | None = None  # start pose: TCP position in the mount frame, z relative to the table top


def _panda_tune(arm) -> None:
    # Menagerie's Panda gripper is a proportional drive toward closed: at a 6-7 cm grasp it squeezes
    # with ~3 N and cans slip out. The real Franka Hand holds 70 N; scale the drive to match.
    grip = arm.actuator("actuator8")
    grip.gainprm[0] *= 20
    grip.biasprm[1] *= 20
    grip.biasprm[2] *= 4
    grip.forcerange = [-140, 140]


PANDA = RobotDef(
    name="panda", xml="franka_emika_panda/panda.xml", base_body="link0", mount="pedestal",
    tcp_body="hand", tcp_offset=(0.0, 0.0, 0.1034), arm_joints=[f"joint{i}" for i in range(1, 8)],
    gripper=[GripperDrive(open=255.0, closed=0.0, actuator="actuator8")],
    finger_bodies=("left_finger", "right_finger"), home=[0.0, -0.3, 0.0, -2.2, 0.0, 1.9, 0.785],
    reach=0.75, shoulder=(0.0, 0.0, 0.333), standoff=0.13, max_opening=0.08, tune=_panda_tune,
    cameras={"wrist": CameraMount("hand", (0.06, 0.0, 0.03), look=(-np.sin(0.35), 0.0, np.cos(0.35)), fovy=75),
             "head": CameraMount("", (-0.22, 0.0, 0.59), look_at_table=True, fovy=62)})

def _google_tune(arm) -> None:
    # Menagerie's gains (kp 10-40) model a compliant robot; under contact and IK-driven targets the arm
    # sags tens of centimetres. Stiffen the servos (with matching damping) so position commands track.
    for act in arm.actuators:
        kp = act.gainprm[0] * 8
        act.gainprm[0] = kp
        act.biasprm[1] = -kp
        act.biasprm[2] = -2 * np.sqrt(kp)
        act.forcerange = [act.forcerange[0] * 2, act.forcerange[1] * 2]


GOOGLE_ROBOT = RobotDef(
    name="google_robot", xml="google_robot/robot.xml", base_body="base_link", mount="floor",
    tcp_body="link_gripper", tcp_offset=(0.0, 0.0, 0.135),
    arm_joints=["joint_torso", "joint_shoulder", "joint_bicep", "joint_elbow", "joint_forearm", "joint_wrist",
                "joint_gripper"],
    gripper=[GripperDrive(open=0.01, closed=1.3, joint="joint_finger_right"),
             GripperDrive(open=0.01, closed=1.3, joint="joint_finger_left")],
    finger_bodies=("link_finger_tip_left", "link_finger_tip_right"),
    home=[-0.25, 1.0, 0.0, 1.8, 0.0, 0.85, 0.0],
    reach=0.62, shoulder=(0.0, -0.167, 0.77), standoff=0.17, max_opening=0.12, footprint=0.42,
    tune=_google_tune, ready_tcp=(0.42, -0.2, 0.3),
    # The real robot's camera sits in the head; here it is a fixed camera at the head-tilt link, aimed at
    # the work surface. The wrist camera is our addition, behind the fingers looking along the approach.
    cameras={"head": CameraMount("", (0.12, 0.0, 1.35), look_at_table=True, fovy=58),
             # Just outside the gripper housing (|x| < 0.05, z < 0.076 in this frame) so it does not fill the view.
             "wrist": CameraMount("link_gripper", (0.068, 0.0, 0.07), look=(-np.sin(0.4), 0.0, np.cos(0.4)),
                                  fovy=80)})

ROBOTS = {"google_robot": GOOGLE_ROBOT, "panda": PANDA}
DEFAULT_ROBOT = "google_robot"


def get_robot(name: str | None) -> RobotDef:
    name = name or os.environ.get("REALSIM_ROBOT", DEFAULT_ROBOT)
    if name not in ROBOTS:
        raise ValueError(f"unknown robot {name!r}; choose from {sorted(ROBOTS)}")
    return ROBOTS[name]


def menagerie_dir() -> Path:
    env = os.environ.get("REALSIM_MENAGERIE")
    if env:
        return Path(env)
    path = Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", MENAGERIE_URL, str(path)], check=True)
    return path


@dataclass
class Placement:
    pos: np.ndarray             # base frame origin (world); z = table height for pedestals, 0 for floor robots
    yaw: float
    pedestal_height: float      # work surface height (the pedestal height for pedestal mounts)
    edge: str
    reachable: list[str]
    shoulder: np.ndarray = None


def task_candidates(spec: SceneSpec, robot: RobotDef) -> list:
    """Objects worth manipulating: graspable, narrow enough for the gripper, and well observed
    (a poorly observed reconstruction is likely a fragment or background clutter)."""
    out = []
    for o in spec.dynamic():
        if o.graspable is False:
            continue
        if min(o.half_extents()[:2]) * 2 > robot.max_opening - 0.01:
            continue
        if o.confidence < 0.45 and o.source == "recon":
            continue
        out.append(o)
    return out


def _dist_to_footprint(o, xy) -> float:
    """Distance from xy to an obstacle's footprint: its oriented rectangle (a bounding circle would
    make a long, thin box such as a desk's cross-bar block the whole side of the desk)."""
    half = o.half_extents()[:2]
    yaw = 2 * np.arctan2(o.quat[3], o.quat[0]) if o.quat is not None else 0.0
    c, s_ = np.cos(-yaw), np.sin(-yaw)
    d = np.asarray(xy, float) - np.asarray(o.pos[:2])
    local = np.array([c * d[0] - s_ * d[1], s_ * d[0] + c * d[1]])
    return float(np.linalg.norm(np.maximum(np.abs(local) - half, 0.0)))


def choose_placement(spec: SceneSpec, robot: RobotDef, prefer: list[str] | None = None) -> Placement:
    support = spec.supports()[0]
    top = support.collision[0]
    cx, cy, zc = top.pos
    hx, hy, hz = top.size
    yaw0 = 2 * np.arctan2(top.quat[3], top.quat[0])
    R = np.array([[np.cos(yaw0), -np.sin(yaw0)], [np.sin(yaw0), np.cos(yaw0)]])
    height = zc + hz
    s = robot.standoff
    candidates = []
    for edge, normal, along, half_along, yaw_local in (("+x", (1, 0), (0, 1), hy, np.pi), ("-x", (-1, 0), (0, 1), hy, 0.0),
                                                      ("+y", (0, 1), (1, 0), hx, -np.pi / 2), ("-y", (0, -1), (1, 0), hx, np.pi / 2)):
        half_n = hx if edge.endswith("x") else hy
        for t in np.linspace(-0.5, 0.5, 15) * max(half_along * 2 - 0.3, 0):
            local = np.array(normal) * (half_n + s) + np.array(along) * t
            candidates.append((f"{edge}@{t:+.2f}", np.array([cx, cy]) + R @ local, yaw0 + yaw_local))
    graspable = task_candidates(spec, robot)
    # Only things standing on the floor block the base; laptops on the desk do not.
    obstacles = [o for o in spec.objects if o.role == "static" and o is not support
                 and o.pos[2] - o.half_extents()[2] < height - 0.05]
    best = None
    for edge, xy, yaw in candidates:
        Ry = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        shoulder = xy + Ry @ np.array(robot.shoulder[:2])
        dists = [np.linalg.norm(np.array(o.pos[:2]) - shoulder) for o in graspable]
        reachable = [o.id for o, d in zip(graspable, dists) if d < robot.reach]
        clear = all(_dist_to_footprint(o, xy) > robot.footprint for o in obstacles)
        score = len(reachable) - 0.05 * float(np.mean(dists) if dists else 0) + (0 if clear else -100)
        if prefer:
            # Do not stand where the arm's sweep would bowl over other movable things at the edge.
            bystanders = [o for o in spec.dynamic() if o.id not in prefer]
            score -= 3.0 * sum(np.linalg.norm(np.array(o.pos[:2]) - shoulder) < 0.3 for o in bystanders)
            # Tasks name their objects: reach those first, and prefer them close to the shoulder.
            pd = [d for o, d in zip(graspable, dists) if o.id in prefer]
            score += 10 * sum(d < robot.reach for d in pd) - 4.0 * float(np.mean([abs(d - 0.45) for d in pd]) if pd else 0)
        if best is None or score > best[0]:
            z = height if robot.mount == "pedestal" else 0.0
            best = (score, Placement(np.array([xy[0], xy[1], z]), float(yaw), float(height), edge, reachable,
                                     np.array([shoulder[0], shoulder[1], z + robot.shoulder[2]])))
    return best[1]


def _xyaxes(look) -> list[float]:
    """MuJoCo camera axes for a camera looking along `look` with image x horizontal (-z_cam = look)."""
    look = np.asarray(look, float)
    look /= np.linalg.norm(look)
    x = np.cross(look, [0.0, 0.0, 1.0])
    if np.linalg.norm(x) < 1e-6:                 # looking straight up/down: use the body's -y as image x
        x = np.array([0.0, -1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(-look, x)
    return list(x) + list(y)


def compose(scene_xml: Path, spec: SceneSpec, robot: RobotDef | str | None = None, placement: Placement | None = None,
            wrist_res=(640, 480), head_res=(640, 480), prefer: list[str] | None = None):
    """Returns (MjSpec, Placement). Robot names are prefixed `robot/`."""
    import mujoco

    robot = robot if isinstance(robot, RobotDef) else get_robot(robot)
    placement = placement or choose_placement(spec, robot, prefer)
    world = mujoco.MjSpec.from_file(str(scene_xml))
    arm = mujoco.MjSpec.from_file(str(menagerie_dir() / robot.xml))
    if robot.tune:
        robot.tune(arm)
    # The scene's lights are dim on purpose (photo textures already contain the real lighting), so give
    # the robot's own materials some self-illumination to keep it at a natural brightness.
    for mat in arm.materials:
        mat.emission = max(mat.emission, 0.45)
    arm.body(robot.tcp_body).add_site(name="tcp", pos=list(robot.tcp_offset), size=[0.005, 0, 0], rgba=[1, 0, 0, 0],
                                      group=5)

    q = yaw_quat(placement.yaw)
    root = world.worldbody.add_body(name="robot_mount", pos=[placement.pos[0], placement.pos[1], 0], quat=q.tolist())
    base_z = placement.pedestal_height if robot.mount == "pedestal" else 0.0
    if robot.mount == "pedestal":
        root.add_geom(name="pedestal_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, base_z / 2],
                      pos=[0, 0, base_z / 2], rgba=[0.15, 0.15, 0.16, 1])
        root.add_geom(name="mast_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.015, 0.28],
                      pos=[-0.22, 0, base_z + 0.28], rgba=[0.2, 0.2, 0.22, 1])

    # Where the head camera should look, in the mount frame: the middle of the work surface in front.
    table_target = np.array([robot.standoff + 0.3, robot.shoulder[1] * 0.5, placement.pedestal_height - 0.05])
    res = {"wrist": wrist_res, "head": head_res}
    for name, cam in robot.cameras.items():
        if cam.body:
            arm.body(cam.body).add_camera(name=name, pos=list(cam.pos), fovy=cam.fovy, xyaxes=_xyaxes(cam.look),
                                          resolution=list(res.get(name, wrist_res)))
        else:
            pos = np.array(cam.pos) + [0, 0, base_z]
            look = table_target - pos if cam.look_at_table else np.array(cam.look)
            root.add_camera(name=name, pos=list(pos), fovy=cam.fovy, xyaxes=_xyaxes(look),
                            resolution=list(res.get(name, head_res)))

    frame = root.add_frame(pos=[0, 0, base_z])
    frame.attach_body(arm.body(robot.base_body), "robot/", "")
    for key in list(world.keys):          # the arm's keyframes no longer match the scene's qpos layout
        world.delete(key)
    return world, placement


def save(world, out_dir: Path) -> Path:
    """Write a self-contained binary model (mesh paths from Menagerie do not survive to_xml)."""
    import mujoco

    model = world.compile()
    path = Path(out_dir) / "robot_scene.mjb"
    mujoco.mj_saveModel(model, str(path), None)
    try:
        (Path(out_dir) / "robot_scene.xml").write_text(world.to_xml())
    except Exception:
        pass
    return path

"""Put a robot into the reconstructed scene, with onboard cameras.

The robot comes from MuJoCo Menagerie (Franka Panda by default), mounted on a pedestal at the edge of
the work surface. Placement is chosen automatically: the edge from which the most graspable objects
are within comfortable reach and the pedestal clears every obstacle. Two onboard cameras are added:
a wrist camera on the hand (like a RealSense D405) and a head camera on a mast behind the base.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from realsim.geometry import yaw_quat
from realsim.scene.spec import SceneSpec

MENAGERIE_URL = "https://github.com/google-deepmind/mujoco_menagerie.git"


@dataclass
class RobotDef:
    name: str
    xml: str                    # path inside menagerie
    base_body: str
    hand_body: str
    tcp_offset: tuple           # TCP position in the hand frame
    arm_joints: list[str]
    gripper_actuator: str
    gripper_open: float
    gripper_closed: float
    home: list[float]
    reach: float
    max_opening: float


PANDA = RobotDef(
    name="panda", xml="franka_emika_panda/panda.xml", base_body="link0", hand_body="hand",
    tcp_offset=(0.0, 0.0, 0.1034), arm_joints=[f"joint{i}" for i in range(1, 8)],
    gripper_actuator="actuator8", gripper_open=255.0, gripper_closed=0.0,
    home=[0.0, -0.3, 0.0, -2.2, 0.0, 1.9, 0.785], reach=0.80, max_opening=0.08)

ROBOTS = {"panda": PANDA}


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
    pos: np.ndarray             # link0 position (world)
    yaw: float
    pedestal_height: float
    edge: str
    reachable: list[str]


def choose_placement(spec: SceneSpec, robot: RobotDef = PANDA, margin: float = 0.13) -> Placement:
    support = spec.supports()[0]
    top = support.collision[0]
    cx, cy, zc = top.pos
    hx, hy, hz = top.size
    yaw0 = 2 * np.arctan2(top.quat[3], top.quat[0])
    R = np.array([[np.cos(yaw0), -np.sin(yaw0)], [np.sin(yaw0), np.cos(yaw0)]])
    height = zc + hz
    candidates = {"+x": (np.array([hx + margin, 0.0]), np.pi), "-x": (np.array([-hx - margin, 0.0]), 0.0),
                  "+y": (np.array([0.0, hy + margin]), -np.pi / 2), "-y": (np.array([0.0, -hy - margin]), np.pi / 2)}
    graspable = [o for o in spec.dynamic() if o.graspable is not False]
    obstacles = [o for o in spec.objects if o.role == "static"]
    best = None
    for edge, (local, yaw_local) in candidates.items():
        xy = np.array([cx, cy]) + R @ local
        yaw = yaw0 + yaw_local
        dists = [np.linalg.norm(np.array(o.pos[:2]) - xy) for o in graspable]
        reachable = [o.id for o, d in zip(graspable, dists) if d < robot.reach - 0.05]
        clear = all(np.linalg.norm(np.array(o.pos[:2]) - xy) > (np.linalg.norm(o.half_extents()[:2]) + 0.2)
                    for o in obstacles)
        score = len(reachable) - 0.01 * sum(dists) + (0 if clear else -100)
        if best is None or score > best[0]:
            best = (score, Placement(np.array([xy[0], xy[1], height]), float(yaw), float(height), edge, reachable))
    return best[1]


def compose(scene_xml: Path, spec: SceneSpec, robot: RobotDef = PANDA, placement: Placement | None = None,
            wrist_res=(640, 480), head_res=(640, 480)):
    """Returns (MjSpec, Placement). Robot names are prefixed `robot/`."""
    import mujoco

    placement = placement or choose_placement(spec, robot)
    world = mujoco.MjSpec.from_file(str(scene_xml))
    arm = mujoco.MjSpec.from_file(str(menagerie_dir() / robot.xml))

    # Menagerie's gripper is a proportional drive toward closed: at a 6-7 cm grasp it squeezes with only
    # ~3 N and cans slip out. The real Franka Hand holds 70 N continuous; scale the drive to match.
    grip = arm.actuator(robot.gripper_actuator)
    grip.gainprm[0] *= 20
    grip.biasprm[1] *= 20
    grip.biasprm[2] *= 4
    grip.forcerange = [-140, 140]

    hand = arm.body(robot.hand_body)
    hand.add_site(name="tcp", pos=list(robot.tcp_offset), size=[0.005, 0, 0], rgba=[1, 0, 0, 0], group=5)
    # Wrist camera: on the back of the hand, looking along the approach axis (+z of the hand) and
    # tilted toward the fingertips. MuJoCo cameras look down their -z axis, so -z_cam ~ +z_hand.
    tilt = np.deg2rad(20)
    look = np.array([-np.sin(tilt), 0.0, np.cos(tilt)])       # in the hand frame
    cx = np.array([0.0, -1.0, 0.0])
    cy = np.cross(-look, cx)
    hand.add_camera(name="wrist", pos=[0.06, 0.0, 0.03], fovy=75.0,
                    xyaxes=list(cx) + list(cy), resolution=list(wrist_res))

    q = yaw_quat(placement.yaw)
    ped = world.worldbody.add_body(name="pedestal", pos=[placement.pos[0], placement.pos[1], 0], quat=q.tolist())
    ped.add_geom(name="pedestal_geom", type=mujoco.mjtGeom.mjGEOM_BOX,
                 size=[0.1, 0.1, placement.pedestal_height / 2], pos=[0, 0, placement.pedestal_height / 2],
                 rgba=[0.15, 0.15, 0.16, 1])
    mast_h = 0.55
    ped.add_geom(name="mast_geom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.015, mast_h / 2],
                 pos=[-0.22, 0, placement.pedestal_height + mast_h / 2], rgba=[0.2, 0.2, 0.22, 1])
    # Head camera high on a mast behind the base, looking past the arm onto the work surface.
    head_h = placement.pedestal_height + mast_h + 0.04
    look = np.array([0.75, 0, -0.66])
    look /= np.linalg.norm(look)
    x = np.array([0, -1.0, 0])
    y = np.cross(-look, x)
    ped.add_camera(name="head", pos=[-0.22, 0, head_h], fovy=62.0, xyaxes=list(x) + list(y),
                   resolution=list(head_res))
    frame = ped.add_frame(pos=[0, 0, placement.pedestal_height])
    frame.attach_body(arm.body(robot.base_body), "robot/", "")
    # The arm's keyframe would not match the scene's qpos layout after attaching: drop keys.
    for key in list(world.keys):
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

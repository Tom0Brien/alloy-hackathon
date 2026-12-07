"""Task-space control: differential IK (mink) on the arm, position actuators track the IK solution.

IK runs on the full simulation model but only the arm joints are allowed to move in the solution
(the objects' free joints and the fingers are frozen with a damping task), so the solver never "moves
the world" to satisfy the hand target.
"""

from __future__ import annotations

from dataclasses import dataclass

import mink
import mujoco
import numpy as np

from realsim.robot.compose import RobotDef


def _actuator_for_joint(model: mujoco.MjModel, joint_id: int) -> int:
    hits = np.flatnonzero((model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT) & (model.actuator_trnid[:, 0] == joint_id))
    if not len(hits):
        raise KeyError(f"no actuator drives joint {model.joint(joint_id).name}")
    return int(hits[0])


def min_jerk(s: float) -> float:
    s = np.clip(s, 0.0, 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


@dataclass
class Pose:
    pos: np.ndarray
    rot: np.ndarray            # 3x3

    def se3(self) -> mink.SE3:
        return mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(self.rot), self.pos)


def top_down(yaw: float) -> np.ndarray:
    """Hand orientation pointing straight down; fingers close along world direction (cos yaw, sin yaw)."""
    z = np.array([0.0, 0.0, -1.0])
    y = np.array([np.cos(yaw), np.sin(yaw), 0.0])     # finger closing axis
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=1)


class ArmController:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, robot: RobotDef, prefix: str = "robot/",
                 control_dt: float = 0.02):
        self.model, self.data, self.robot = model, data, robot
        self.control_dt = control_dt
        self.substeps = max(1, round(control_dt / model.opt.timestep))
        self.cfg = mink.Configuration(model)
        self.joint_ids = [model.joint(prefix + j).id for j in robot.arm_joints]
        self.qadr = np.array([model.jnt_qposadr[j] for j in self.joint_ids])
        self.dofadr = np.array([model.jnt_dofadr[j] for j in self.joint_ids])
        self.act = np.array([_actuator_for_joint(model, j) for j in self.joint_ids])
        self.grip = np.array([model.actuator(prefix + g.actuator).id if g.actuator
                              else _actuator_for_joint(model, model.joint(prefix + g.joint).id) for g in robot.gripper])
        self.grip_open = np.array([g.open for g in robot.gripper])
        self.grip_closed = np.array([g.closed for g in robot.gripper])
        self.prefix = prefix
        self.tcp = prefix + "tcp"
        self.task = mink.FrameTask(self.tcp, "site", position_cost=1.0, orientation_cost=0.6, lm_damping=1e-3)
        self.posture = mink.PostureTask(model, cost=5e-3)
        frozen = np.ones(model.nv, bool)
        frozen[self.dofadr] = False
        self.frozen = np.flatnonzero(frozen)
        self.limits = [mink.ConfigurationLimit(model)]
        self.constraints = ([mink.DofFreezingTask(model, dof_indices=self.frozen.tolist())]
                            if len(self.frozen) else [])
        lim = [j for j in range(model.njnt) if model.jnt_limited[j] and model.jnt_type[j] in (2, 3)]
        self._lim_adr = np.array([model.jnt_qposadr[j] for j in lim], int)
        self._lim_lo = np.array([model.jnt_range[j][0] for j in lim]) + 1e-6
        self._lim_hi = np.array([model.jnt_range[j][1] for j in lim]) - 1e-6
        self.q_cmd = data.qpos[self.qadr].copy()
        self.grip_cmd = self.grip_open.copy()
        self.callbacks = []

    def reset_home(self) -> None:
        self.data.qpos[self.qadr] = self.robot.home
        self.data.ctrl[self.act] = self.robot.home
        self.data.ctrl[self.grip] = self.grip_open
        mujoco.mj_forward(self.model, self.data)
        self.q_cmd = np.array(self.robot.home, float)
        self.cfg.update(self.data.qpos)
        self.posture.set_target(self.data.qpos.copy())

    def solve_kinematic(self, target: Pose, iters: int = 400) -> np.ndarray:
        """Joint configuration reaching `target` (no physics), starting from the current command."""
        for _ in range(iters):
            self._ik(target, iters=1)
        return self.q_cmd.copy()

    def reset_ready(self, target: Pose) -> float:
        """Start from home, then jump the arm to an IK solution for `target` (a pose above the table)."""
        self.reset_home()
        q = self.solve_kinematic(target)
        self.data.qpos[self.qadr] = q
        self.data.ctrl[self.act] = q
        mujoco.mj_forward(self.model, self.data)
        self.q_cmd = q.copy()
        self.posture.set_target(self.data.qpos.copy())
        return float(np.linalg.norm(self.tcp_pose().pos - target.pos))

    def tcp_pose(self) -> Pose:
        sid = self.model.site(self.tcp).id
        return Pose(self.data.site_xpos[sid].copy(), self.data.site_xmat[sid].reshape(3, 3).copy())

    def _ik(self, target: Pose, iters: int = 3) -> None:
        q = self.data.qpos.copy()
        q[self.qadr] = self.q_cmd
        # Contacts can push joints a hair past their limits; an infeasible start makes the QP fail.
        q[self._lim_adr] = np.clip(q[self._lim_adr], self._lim_lo, self._lim_hi)
        self.cfg.update(q)
        self.task.set_target(target.se3())
        for _ in range(iters):
            vel = mink.solve_ik(self.cfg, [self.task, self.posture], self.control_dt, "daqp", damping=1e-3,
                                limits=self.limits, constraints=self.constraints)
            self.cfg.integrate_inplace(vel, self.control_dt)
        self.q_cmd = self.cfg.q[self.qadr].copy()

    def step(self) -> None:
        self.data.ctrl[self.act] = self.q_cmd
        self.data.ctrl[self.grip] = self.grip_cmd
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        for cb in self.callbacks:
            cb()

    def move_to(self, target: Pose, duration: float, settle: float = 0.15) -> float:
        """Min-jerk Cartesian move; returns the final TCP position error (m)."""
        start = self.tcp_pose()
        from scipy.spatial.transform import Rotation, Slerp

        slerp = Slerp([0, 1], Rotation.from_matrix([start.rot, target.rot]))
        n = max(1, int(duration / self.control_dt))
        for k in range(1, n + 1):
            s = min_jerk(k / n)
            pose = Pose(start.pos + s * (target.pos - start.pos), slerp([s]).as_matrix()[0])
            self._ik(pose)
            self.step()
        for _ in range(int(settle / self.control_dt)):
            self._ik(target, iters=1)
            self.step()
        return float(np.linalg.norm(self.tcp_pose().pos - target.pos))

    def gripper(self, closed: bool, duration: float = 0.6) -> None:
        self.grip_cmd = self.grip_closed if closed else self.grip_open
        for _ in range(int(duration / self.control_dt)):
            self.step()

    def finger_gap(self) -> float:
        a = self.model.body(self.prefix + self.robot.finger_bodies[0]).id
        b = self.model.body(self.prefix + self.robot.finger_bodies[1]).id
        return float(np.linalg.norm(self.data.xpos[a] - self.data.xpos[b]))

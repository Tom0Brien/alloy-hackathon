"""Robot tasks in the reconstructed scene, with outcome checks and failure reasons.

A task file (YAML) lists tasks; `auto_tasks` proposes pick-and-place tasks for every graspable object
within reach when none are given. The scripted pick-and-place is the reference controller; a learned
policy can replace it behind the same `Rollout` (observations from the onboard cameras, actions as
TCP targets + gripper), and the same checks score it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import yaml

from realsim.geometry import quat_to_mat
from realsim.project import Run, write_json
from realsim.robot.compose import Placement, RobotDef, compose, get_robot, save, task_candidates
from realsim.robot.controller import ArmController, Pose, top_down
from realsim.robot.record import Recorder
from realsim.scene.spec import ObjectSpec, SceneSpec


@dataclass
class Task:
    name: str
    type: str = "pick_place"
    object: str = ""
    place_xy: list[float] | None = None          # explicit target on the support
    place_near: str | None = None                # or next to another object
    offset: list[float] = field(default_factory=lambda: [0.0, 0.15])
    instruction: str = ""


def load_tasks(path: Path) -> list[Task]:
    data = yaml.safe_load(Path(path).read_text())
    return [Task(**t) for t in data.get("tasks", data if isinstance(data, list) else [])]


def _free_spot(spec: SceneSpec, obj: ObjectSpec, shoulder_xy: np.ndarray, reach: float, rng) -> list[float] | None:
    top = spec.supports()[0].collision[0]
    hx, hy = top.size[0] - 0.08, top.size[1] - 0.08
    others = [o for o in spec.dynamic() if o.id != obj.id]
    r_obj = np.linalg.norm(obj.half_extents()[:2])
    for _ in range(400):
        xy = np.array(top.pos[:2]) + rng.uniform([-hx, -hy], [hx, hy])
        if not 0.25 < np.linalg.norm(xy - shoulder_xy) < reach - 0.08:
            continue
        if np.linalg.norm(xy - np.array(obj.pos[:2])) < 0.12:
            continue
        if all(np.linalg.norm(xy - np.array(o.pos[:2])) > r_obj + np.linalg.norm(o.half_extents()[:2]) + 0.04
               for o in others):
            return xy.round(3).tolist()
    return None


def auto_tasks(spec: SceneSpec, placement: Placement, robot: RobotDef | str | None = None, seed: int = 0) -> list[Task]:
    robot = robot if isinstance(robot, RobotDef) else get_robot(robot)
    rng = np.random.default_rng(seed)
    tasks = []
    for o in task_candidates(spec, robot):
        if o.id not in placement.reachable:
            continue
        spot = _free_spot(spec, o, placement.shoulder[:2], robot.reach, rng)
        if spot:
            tasks.append(Task(name=f"move_{o.id}", object=o.id, place_xy=spot,
                              instruction=f"pick up the {o.label} and put it down at {spot}"))
    return tasks


def _add_observer(world, run: Run, spec: SceneSpec, placement: Placement, resolution) -> int | None:
    """A camera at one of the capture video's own poses, framing the robot and the objects it will
    handle. The scene matches reality best from viewpoints that were filmed, so this is the most
    photoreal way to watch the robot (and enhancement can draw on that exact real frame)."""
    from realsim.geometry import cam_pose_cv_to_mujoco, fovy_from_intrinsics
    from realsim.recon.base import Reconstruction

    if not run.recon_npz.exists():
        return None
    recon = Reconstruction.load(run.recon_npz)
    H, W = recon.hw
    targets = [np.array(o.pos) for o in spec.dynamic() if o.id in placement.reachable]
    base_top = np.array([placement.pos[0], placement.pos[1], placement.pedestal_height + 0.4])
    points = np.array(targets + [base_top, placement.shoulder])
    best, best_score = None, -np.inf
    for i in range(recon.n):
        w2c = np.linalg.inv(recon.cam_to_world[i])
        pc = points @ w2c[:3, :3].T + w2c[:3, 3]
        if (pc[:, 2] <= 0.2).any():
            continue
        uv = pc[:, :2] / pc[:, 2:3] * np.diag(recon.K[i])[:2] + recon.K[i][:2, 2]
        margin = np.minimum(np.minimum(uv[:, 0], W - uv[:, 0]) / W, np.minimum(uv[:, 1], H - uv[:, 1]) / H)
        # Prefer views that keep the robot at a distance (it should not fill the frame) and see the
        # targets from the front rather than over the robot's shoulder.
        dist = float(np.linalg.norm(recon.cam_to_world[i][:3, 3][:2] - placement.pos[:2]))
        behind = float(np.linalg.norm(recon.cam_to_world[i][:3, 3][:2] - np.mean(points[:-2, :2], 0)) < dist)
        score = margin.min() + 0.2 * margin.mean() + 0.15 * min(dist, 2.5) + 0.1 * behind
        if score > best_score:
            best, best_score = i, score
    if best is None:
        return None
    T = recon.cam_to_world[best].copy()
    # The filmed poses rarely frame a robot that stands where nobody stood with the phone. Search a ring
    # of viewpoints around the robot and its targets for one with clear lines of sight (ray-cast in the
    # compiled scene) that is close in direction to where the video was filmed from, where the
    # reconstruction is most complete.
    import mujoco

    C = np.mean(points, 0)
    C[2] = placement.pedestal_height + 0.25
    model = world.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    robot_bodies = {i for i in range(model.nbody) if model.body(i).name.startswith("robot/")}
    look_pts = points
    cams = recon.cam_to_world[:, :3, 3]
    cam_dirs = (cams[:, :2] - C[:2]) / np.linalg.norm(cams[:, :2] - C[:2], axis=1, keepdims=True)
    best_view, best_s = None, -np.inf
    for az in np.radians(np.arange(0, 360, 15)):
        for radius, elev in ((1.1, 0.6), (1.5, 0.75), (1.9, 0.95), (2.3, 1.1)):
            dxy = np.array([np.cos(az), np.sin(az)])
            p = np.array([C[0] + radius * dxy[0], C[1] + radius * dxy[1], C[2] + elev])
            clear = 0
            for q in look_pts:
                vec = q - p
                geomid = np.zeros(1, np.int32)
                dist = mujoco.mj_ray(model, data, p, vec / np.linalg.norm(vec), None, 1, -1, geomid)
                hit_robot = geomid[0] >= 0 and model.geom_bodyid[geomid[0]] in robot_bodies
                if dist < 0 or dist > np.linalg.norm(vec) - 0.12 or hit_robot:
                    clear += 1
            # Stay within the region the video was filmed from: the room backdrop is only right
            # from viewpoints like the capture's (from outside it, walls show what was in front of them).
            if np.any(p[:2] < cams[:, :2].min(0) - 0.3) or np.any(p[:2] > cams[:, :2].max(0) + 0.3):
                continue
            # the camera itself must be in free space
            inside = mujoco.mj_ray(model, data, p, np.array([0.0, 0.0, -1.0]), None, 1, -1, np.zeros(1, np.int32))
            near_filmed = float(np.max(cam_dirs @ dxy))
            s_ = 3.0 * clear / len(look_pts) + near_filmed - 0.2 * radius + (0 if inside > 0.3 else -5)
            if s_ > best_s:
                best_s, best_view = s_, p
    if best_view is not None:
        p = best_view
        z = (C - p) / np.linalg.norm(C - p)
        x = np.cross(z, [0.0, 0.0, 1.0])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        T[:3, :3] = np.stack([x, y, z], 1)
        T[:3, 3] = p
    pos, quat = cam_pose_cv_to_mujoco(T)
    # A free viewpoint: landscape, 16:9, a natural 50-degree field of view.
    w = int(round(resolution[0] * 4 / 3 / 16) * 16)
    h = int(round(w * 9 / 16 / 16) * 16)
    world.worldbody.add_camera(name="observer", pos=list(pos), quat=list(quat),
                               fovy=50.0, resolution=[w, h])
    return best


class Rollout:
    def __init__(self, run: Run, spec: SceneSpec, cameras=("head", "wrist", "observer"), fps: int = 30,
                 resolution=(640, 480), splat: bool = False, robot: RobotDef | str | None = None,
                 prefer: list[str] | None = None):
        self.run, self.spec = run, spec
        self.robot = robot if isinstance(robot, RobotDef) else get_robot(robot)
        world, self.placement = compose(run.scene / "scene.xml", spec, self.robot, wrist_res=resolution,
                                        head_res=resolution, prefer=prefer)
        self.observer_frame = None
        if "observer" in cameras:
            self.observer_frame = _add_observer(world, run, spec, self.placement, resolution)
        self.model = world.compile()
        save(world, run.scene)
        self.data = mujoco.MjData(self.model)
        names = {self.model.camera(i).name for i in range(self.model.ncam)}
        self.cameras = [c if c in names else f"robot/{c}" for c in cameras
                        if c in names or f"robot/{c}" in names]
        self.fps = fps
        self.splat = None
        if splat:
            from realsim.render.hybrid import SplatScene
            self.splat = SplatScene(run.splat)

    def _free_spot(self, oid: str, start_xy, want_xy, half) -> tuple[np.ndarray, bool]:
        """The requested place target if it is free, else the nearest free spot. Free means on the
        support, within reach, clear of every other object's footprint (plus the held object's
        radius and a margin), with the straight carry path clear of anything taller than the desk."""
        from realsim.robot.compose import _dist_to_footprint

        sup = self.spec.supports()[0]
        top = sup.collision[0]
        r_obj = float(max(half[0], half[1]))
        others = [o for o in self.spec.objects if o.id != oid and o.role != "support"]
        tall = [o for o in others if o.pos[2] + o.half_extents()[2] > top.pos[2] + top.size[2] + 0.1]
        c, s_ = np.cos(self.placement.yaw), np.sin(self.placement.yaw)
        shoulder = np.asarray(self.placement.pos[:2]) + np.array([[c, -s_], [s_, c]]) @ np.asarray(self.robot.shoulder[:2])
        reach = self.robot.reach * 0.9

        def free(xy) -> float:
            if abs(xy[0] - top.pos[0]) > top.size[0] - r_obj - 0.02 or abs(xy[1] - top.pos[1]) > top.size[1] - r_obj - 0.02:
                return None
            if np.linalg.norm(xy - shoulder) > reach:
                return None
            clear = min([_dist_to_footprint(o, xy) for o in others] or [1.0]) - r_obj
            # The object is carried ~10 cm up: only things taller than that block the way.
            path = min([_dist_to_footprint(o, start_xy + f * (xy - start_xy))
                        for o in tall for f in np.linspace(0.25, 1.0, 6)] or [1.0]) - r_obj
            return min(clear, path + 0.01)

        want = np.asarray(want_xy, float)
        f0 = free(want)
        if f0 is not None and f0 >= 0.02:
            return want, False
        # Nearest free spot; if the desk is crowded everywhere, the roomiest reachable one.
        best, best_key = want, None
        for rad in np.arange(0.05, 0.6, 0.025):
            for a in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                xy = want + rad * np.array([np.cos(a), np.sin(a)])
                if np.linalg.norm(xy - np.asarray(start_xy)) < 0.08:
                    continue
                f = free(xy)
                if f is None:
                    continue
                key = (f >= 0.02, -rad if f >= 0.02 else f)
                if best_key is None or key > best_key:
                    best, best_key = xy, key
        return best, best_key is not None

    def _clear_grip_yaw(self, oid: str, p0, half, grasp_z: float, base_to_obj: float) -> float:
        """For a round object any closing direction works, so close the fingers where there is room:
        the yaw whose two fingertips are farthest from neighbouring objects (a can beside a laptop is
        approached with the fingers either side along the laptop, not into it)."""
        from realsim.robot.compose import _dist_to_footprint

        others = [o for o in self.spec.objects if o.id != oid and o.role != "support"
                  and o.pos[2] + o.half_extents()[2] > grasp_z - 0.06]
        best = None
        for yaw in np.linspace(0, np.pi, 12, endpoint=False):
            d = np.array([np.cos(yaw), np.sin(yaw)])
            tips = [p0[:2] + sgn * (max(half[0], half[1]) + 0.03) * d for sgn in (1, -1)]
            clear = min([_dist_to_footprint(o, t) for o in others for t in tips] or [1.0])
            # |cos| = 1 is the wrist's natural yaw for this reach (see the narrow-axis rule above).
            natural = abs(np.cos(yaw - base_to_obj - np.pi / 2))
            # Ties within 1 cm go to the least twisted wrist.
            key = (round(min(clear, 0.08) / 0.01), natural)
            if best is None or key > best[0]:
                best = (key, yaw)
        yaw = float(best[1])
        if np.cos(yaw - base_to_obj - np.pi / 2) < 0:
            yaw += np.pi
        return yaw

    def _object_state(self, oid: str):
        bid = self.model.body(oid).id
        return self.data.xpos[bid].copy(), self.data.xmat[bid].reshape(3, 3).copy()

    def run_task(self, task: Task) -> dict:
        mujoco.mj_resetData(self.model, self.data)
        ctl = ArmController(self.model, self.data, self.robot)
        if self.robot.ready_tcp is not None:
            c, s_ = np.cos(self.placement.yaw), np.sin(self.placement.yaw)
            rx, ry, rz = self.robot.ready_tcp
            ready = np.array([self.placement.pos[0] + c * rx - s_ * ry, self.placement.pos[1] + s_ * rx + c * ry,
                              self.placement.pedestal_height + rz])
            ctl.reset_ready(Pose(ready, top_down(self.placement.yaw + np.pi / 2)))
        else:
            ctl.reset_home()
        for _ in range(int(0.5 / ctl.control_dt)):           # let objects settle under the arm
            ctl.step()
        out_dir = self.run.task(task.name)
        bodies = {o.id: self.model.body(o.id).id for o in self.spec.dynamic()}
        rec = Recorder(self.model, self.data, self.cameras, out_dir, self.fps, bodies, splat=self.splat)
        ctl.callbacks.append(rec.maybe_capture)
        rec.maybe_capture()

        obj = self.spec.get(task.object)
        start = {oid: self._object_state(oid) for oid in bodies}
        p0, R0 = start[task.object]
        if task.place_near:
            target_xy = np.array(self._object_state(task.place_near)[0][:2]) + np.array(task.offset)
        else:
            target_xy = np.array(task.place_xy)
        target_xy, moved = self._free_spot(task.object, p0[:2], target_xy, obj.half_extents())
        if moved:
            print(f"{task.name}: place target moved to free desk at {np.round(target_xy, 3).tolist()}", flush=True)
        half = obj.half_extents()
        # Close the fingers across the object's narrow horizontal axis.
        axes = R0[:2, :2]
        narrow = 0 if half[0] <= half[1] else 1
        grip_yaw = float(np.arctan2(axes[1, narrow], axes[0, narrow]))
        base_to_obj = np.arctan2(p0[1] - self.placement.pos[1], p0[0] - self.placement.pos[0])
        # Choose the equivalent yaw (mod pi) that keeps the wrist least twisted relative to the base.
        if np.cos(grip_yaw - base_to_obj - np.pi / 2) < 0:
            grip_yaw += np.pi
        top_z = p0[2] + half[2]
        support_top = self.placement.pedestal_height
        # Hold round the middle when the fingertips allow it: a 2-3 cm rim grip slips under carry.
        grasp_z = max(top_z - min(0.06, half[2] * 1.0), support_top + 0.012)
        if abs(half[0] - half[1]) < 0.006:
            grip_yaw = self._clear_grip_yaw(task.object, p0, half, grasp_z, base_to_obj)
        rot = top_down(grip_yaw)
        phases = []

        def phase(name, fn):
            err = fn()
            phases.append({"phase": name, "t": round(float(self.data.time), 3),
                           "tcp_error_m": round(err, 4) if isinstance(err, float) else None})

        phase("pregrasp", lambda: ctl.move_to(Pose(np.array([p0[0], p0[1], top_z + 0.12]), rot), 2.0))
        phase("descend", lambda: ctl.move_to(Pose(np.array([p0[0], p0[1], grasp_z]), rot), 1.2))
        phase("close", lambda: ctl.gripper(True, 0.8))
        gap_closed = ctl.finger_gap()
        phase("lift", lambda: ctl.move_to(Pose(np.array([p0[0], p0[1], top_z + 0.15]), rot), 1.2))
        lifted_z = self._object_state(task.object)[0][2]
        # Rotate the hand with the arm's sweep about the base (joint 1), so the wrist keeps its pose
        # relative to the forearm instead of winding joint 7 into its limit.
        sweep = np.arctan2(target_xy[1] - self.placement.pos[1], target_xy[0] - self.placement.pos[0]) - base_to_obj
        rot_place = top_down(grip_yaw + sweep)
        mid_xy = (np.array(p0[:2]) + target_xy) / 2
        # Slow and low: a lagging arm swings the payload, and a grasp slips under that inertia.
        phase("carry", lambda: (ctl.move_to(Pose(np.array([mid_xy[0], mid_xy[1], top_z + 0.12]),
                                                 top_down(grip_yaw + sweep / 2)), 2.0),
                                ctl.move_to(Pose(np.array([target_xy[0], target_xy[1], top_z + 0.10]), rot_place),
                                            2.0))[1])
        carried = self._object_state(task.object)[0]
        place_z = support_top + (grasp_z - support_top) + 0.008
        phase("lower", lambda: ctl.move_to(Pose(np.array([target_xy[0], target_xy[1], place_z]), rot_place), 1.2))
        phase("release", lambda: ctl.gripper(False, 0.6))
        phase("retreat", lambda: ctl.move_to(Pose(np.array([target_xy[0], target_xy[1], top_z + 0.15]), rot_place),
                                             1.0))
        for _ in range(int(0.8 / ctl.control_dt)):
            ctl.step()
        cams = rec.close()

        p1, R1 = self._object_state(task.object)
        tilt = float(np.rad2deg(np.arccos(np.clip((R0[:, 2] @ R1[:, 2]), -1, 1))))
        place_err = float(np.linalg.norm(p1[:2] - target_xy))
        others_moved = {oid: round(float(np.linalg.norm(self._object_state(oid)[0] - st[0])), 4)
                        for oid, st in start.items() if oid != task.object}
        knocked = [oid for oid, d in others_moved.items() if d > 0.02]
        reasons = []
        if lifted_z - p0[2] < 0.05:
            reasons.append("not_lifted")
        elif carried[2] - p0[2] < 0.05 or np.linalg.norm(carried[:2] - target_xy) > 0.06:
            reasons.append("dropped_in_transit")
        if p1[2] < support_top - 0.05:
            reasons.append("fell_off")
        if tilt > 25:
            reasons.append("tipped")
        if place_err > 0.04 and "not_lifted" not in reasons:
            reasons.append("missed_target")
        if knocked:
            reasons.append("knocked_other_objects")
        result = {"task": task.__dict__, "success": not reasons, "failure_reasons": reasons,
                  "place_error_m": round(place_err, 4), "final_tilt_deg": round(tilt, 1),
                  "gripper_gap_after_close_m": round(gap_closed, 4), "others_moved_m": others_moved,
                  "phases": phases, "cameras": cams, "observer_keyframe": self.observer_frame, "robot": self.robot.name, "robot_base": self.placement.pos.tolist(),
                  "robot_yaw": self.placement.yaw, "sim_time_s": round(float(self.data.time), 2)}
        write_json(out_dir / "result.json", result)
        return result


def run_tasks(run: Run, tasks: list[Task] | None = None, resolution=(640, 480), fps: int = 30,
              splat: bool = False, robot: str | None = None) -> list[dict]:
    spec = SceneSpec.load(run.scene_json)
    rollout = Rollout(run, spec, resolution=resolution, fps=fps, splat=splat, robot=robot,
                      prefer=[t.object for t in tasks] if tasks else None)
    tasks = tasks or auto_tasks(spec, rollout.placement, rollout.robot)
    if not tasks:
        raise RuntimeError("no feasible tasks: no graspable object within reach (check labels/graspable)")
    results = [rollout.run_task(t) for t in tasks]
    write_json(run.dir("tasks") / "summary.json", {
        "robot": rollout.robot.name,
        "placement": {"pos": rollout.placement.pos.tolist(), "yaw": rollout.placement.yaw,
                      "edge": rollout.placement.edge, "reachable": rollout.placement.reachable},
        "results": [{"task": r["task"]["name"], "success": r["success"], "reasons": r["failure_reasons"]}
                    for r in results]})
    return results


__all__ = ["Task", "auto_tasks", "load_tasks", "run_tasks", "quat_to_mat"]

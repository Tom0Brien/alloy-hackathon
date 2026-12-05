"""Franka clears cans off a desk into a bin, in a scene published by the pipeline.

The scene is any USD asset that follows the task contract: prims tagged with ``task:role`` for the
desk (``support``), the cans (``target``), the bin (``goal``, with ``task:goal_min``/``task:goal_max``
bounds) and the robot mount (``robot_base``). Generated and scanned desks are evaluated the same way.
"""

from typing import Literal

import antioch

logger = antioch.Logger("desk")

# Scene contract; must match pipeline/spec.py (tests/test_pipeline.py checks this).
ROLE_KEY = "task:role"
ROLE_SUPPORT = "support"
ROLE_TARGET = "target"
ROLE_GOAL = "goal"
ROLE_ROBOT_BASE = "robot_base"
GOAL_MIN_KEY = "task:goal_min"
GOAL_MAX_KEY = "task:goal_max"
ROBOT_TYPE_KEY = "task:robot"
ROLE_CLUTTER = "clutter"
ROLE_OBSTACLE = "obstacle"

FRANKA_EXTENSION = "isaacsim.robot.experimental.manipulators.examples"
HAND_TO_FINGERTIP_M = 0.10  # panda_hand origin sits about this far above the fingertip pads
GRIP_BELOW_TOP_M = 0.03  # grasp the can this far below its top rim
CLEARANCE_M = 0.15  # hover height above the grasp/release point
RELEASE_ABOVE_RIM_M = 0.04  # can bottom clearance over the bin rim (goal_max z) when released
SAMPLE_EVERY = 6  # log at 10 Hz with 60 Hz physics
VIDEO_EVERY = 2  # 30 fps video of 60 Hz physics, so it plays at true sim speed
VIDEO_SIZE = (960, 540)

# (phase, physics steps). Budgets follow NVIDIA's FrankaPickPlace, which is tuned for 60 Hz.
PHASES = (
    ("above", 90),
    ("descend", 60),
    ("close", 30),
    ("lift", 60),
    ("carry", 120),
    ("lower", 45),  # down into the bin once past any clutter (a no-op without clutter)
    ("release", 30),
    ("retreat", 40),
)


CLUTTER_CLEARANCE_M = 0.05  # carried can's bottom clears the tallest clutter by this much
HAND_MARGIN_M = 0.04  # hand / fingertip half-width for the clutter-contact proxy


CLUTTER_PATH_MARGIN_M = 0.08  # can radius + hand half-width: how close a carry path may pass beside clutter


def path_crosses_box(path, box: dict, margin: float = CLUTTER_PATH_MARGIN_M) -> bool:
    """Whether the straight XY segment ``path = (a, b)`` passes within ``margin`` of the box's footprint."""
    import math

    (ax, ay), (bx, by) = path[0][:2], path[1][:2]
    n = max(2, int(math.dist((ax, ay), (bx, by)) / 0.01) + 1)
    lo, hi = box["min"], box["max"]
    for k in range(n + 1):
        x, y = ax + (bx - ax) * k / n, ay + (by - ay) * k / n
        if lo[0] - margin <= x <= hi[0] + margin and lo[1] - margin <= y <= hi[1] + margin:
            return True
    return False


def clutter_safe_hand_z(task: dict, height: float, path=None) -> float:
    """Lowest hand height that keeps a carried can of ``height`` above clutter (-inf if none is in the way).

    With ``path = (from_xy, to_xy)`` only clutter that the carry passes over (or beside) counts; without it,
    all clutter does.
    """
    boxes = task["clutter"] if path is None else [b for b in task["clutter"] if path_crosses_box(path, b)]
    if not boxes:
        return float("-inf")
    top = max(box["max"][2] for box in boxes)
    return top + CLUTTER_CLEARANCE_M + height - GRIP_BELOW_TOP_M + HAND_TO_FINGERTIP_M


def inside_box(point, box: dict, margin_xy: float, margin_z: float) -> bool:
    lo, hi = box["min"], box["max"]
    return (
        lo[0] - margin_xy <= point[0] <= hi[0] + margin_xy
        and lo[1] - margin_xy <= point[1] <= hi[1] + margin_xy
        and lo[2] - margin_z <= point[2] <= hi[2] + margin_z
    )


def clutter_contacts(task: dict, hand_pos, can_positions, seen: dict, t: float, index: int, phase: str) -> list[str]:
    """Proxy for contact with clutter: the hand, fingertips or a can entering a clutter box (plus margins).

    Records the first time each (object, clutter) pair meets in ``seen``; returns newly recorded labels.
    """
    import numpy as np

    hand_pos = np.asarray(hand_pos, dtype=float)
    probes = [("hand", hand_pos, HAND_MARGIN_M, HAND_MARGIN_M)]
    probes.append(("fingertips", hand_pos - np.array([0.0, 0.0, HAND_TO_FINGERTIP_M]), HAND_MARGIN_M, HAND_MARGIN_M))
    for j, pos in enumerate(can_positions):
        probes.append((f"can_{j}", np.asarray(pos), 0.0265, task["target_heights"][j] / 2))
    new = []
    for what, point, mxy, mz in probes:
        for box in task["clutter"]:
            key = f"{what}~{box['name']}"
            if key not in seen and inside_box(point, box, mxy, mz):
                seen[key] = {"t": round(t, 2), "while_can": index, "phase": phase}
                new.append(key)
    return new


class SimTimeVideo:
    """Review video timed by simulation steps, not wall clock.

    Encodes an H.264 ``video.mp4`` through ffmpeg when the engine image has it. Otherwise (the pinned
    0.5.748 image has none) it stores JPEG frames in ``video_frames.zip`` plus the frame rate, and
    ``python -m pipeline`` encodes the MP4 locally after download.
    """

    def __init__(self, directory, size: tuple[int, int], fps: float) -> None:
        import shutil
        import subprocess
        import zipfile

        self.size, self.fps, self.frames = size, fps, 0
        ffmpeg = shutil.which("ffmpeg")
        self._process = self._zip = None
        if ffmpeg:
            self.path = directory / "video.mp4"
            self._process = subprocess.Popen(
                [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{size[0]}x{size[1]}", "-framerate", f"{fps:g}", "-i", "pipe:0",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(self.path)],
                stdin=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        else:
            self.path = directory / "video_frames.zip"
            self._zip = zipfile.ZipFile(self.path, "w", compression=zipfile.ZIP_STORED)
            self._zip.writestr("fps.txt", f"{fps:g}")

    def write(self, rgb) -> None:
        if rgb.shape[1] != self.size[0] or rgb.shape[0] != self.size[1]:
            return
        if self._process is not None:
            self._process.stdin.write(rgb.tobytes())
        else:
            import io

            from PIL import Image

            buffer = io.BytesIO()
            Image.fromarray(rgb).save(buffer, format="JPEG", quality=85)
            self._zip.writestr(f"frame_{self.frames:05d}.jpg", buffer.getvalue())
        self.frames += 1

    def close(self) -> int:
        if self._process is not None:
            self._process.stdin.close()
            stderr = self._process.stderr.read().decode(errors="replace")
            if self._process.wait() != 0:
                raise RuntimeError(f"ffmpeg failed: {stderr[-500:]}")
        else:
            self._zip.close()
        return self.frames


def tilt_deg(quat_wxyz) -> float:
    """Angle between the body's Z axis and world Z, from a (w, x, y, z) quaternion."""
    import math

    _, x, y, _ = (float(v) for v in quat_wxyz)
    cos_tilt = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    return math.degrees(math.acos(cos_tilt))


def discover(stage, root_path: str) -> dict:
    """Read the task contract from a loaded scene."""
    import math

    from pxr import Usd, UsdGeom

    found = {ROLE_SUPPORT: [], ROLE_TARGET: [], ROLE_GOAL: [], ROLE_ROBOT_BASE: [], ROLE_CLUTTER: [], ROLE_OBSTACLE: []}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
        role = prim.GetCustomDataByKey(ROLE_KEY)
        if role in found:
            found[role].append(prim)
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    xforms = UsdGeom.XformCache()
    support_top = max(bounds.ComputeWorldBound(p).ComputeAlignedRange().GetMax()[2] for p in found[ROLE_SUPPORT])
    goal = found[ROLE_GOAL][0]
    to_world = xforms.GetLocalToWorldTransform(stage.GetPrimAtPath(root_path))
    goal_min = to_world.Transform(goal.GetCustomDataByKey(GOAL_MIN_KEY))
    goal_max = to_world.Transform(goal.GetCustomDataByKey(GOAL_MAX_KEY))
    mount_prim = found[ROLE_ROBOT_BASE][0]
    mount_xf = xforms.GetLocalToWorldTransform(mount_prim)
    mount = mount_xf.ExtractTranslation()
    mount_yaw = math.atan2(mount_xf[0][1], mount_xf[0][0])
    support_box = bounds.ComputeWorldBound(found[ROLE_SUPPORT][0]).ComputeAlignedRange()
    targets = sorted(found[ROLE_TARGET], key=lambda p: p.GetCustomDataByKey("task:index") or 0)
    heights = [bounds.ComputeWorldBound(p).ComputeAlignedRange().GetSize()[2] for p in targets]
    return {
        "support_top_z": float(support_top),
        "goal_min": [float(v) for v in goal_min],
        "goal_max": [float(v) for v in goal_max],
        "mount": [float(v) for v in mount],
        "mount_yaw": float(mount_yaw),
        "robot_type": mount_prim.GetCustomDataByKey(ROBOT_TYPE_KEY) or "franka_pedestal",
        "support_min_xy": [float(support_box.GetMin()[0]), float(support_box.GetMin()[1])],
        "support_max_xy": [float(support_box.GetMax()[0]), float(support_box.GetMax()[1])],
        "targets": [str(p.GetPath()) for p in targets],
        "target_heights": [float(h) for h in heights],
        "clutter": [_box_record(bounds, p) for p in found[ROLE_CLUTTER]],
        "obstacles": [_box_record(bounds, p) for p in found[ROLE_OBSTACLE]],
    }


def _box_record(bounds, prim) -> dict:
    box = bounds.ComputeWorldBound(prim).ComputeAlignedRange()
    name = prim.GetCustomDataByKey("task:name") or prim.GetName()
    return {"name": f"{name}@{prim.GetName()}", "min": [float(v) for v in box.GetMin()], "max": [float(v) for v in box.GetMax()]}


REVIEW_OFFSET = (1.15, -1.45, 0.95)  # eye relative to the look-at point: elevated front-right three-quarter view
REVIEW_FOCAL_MM = 22.0
DROP_SPREAD = 0.4  # spread drop points across this fraction of the bin opening's half-width
# Drop-point quadrant per can (cycled): opposite corners first so consecutive cans don't land on each other.
DROP_PATTERN = ((-1, -1), (1, 1), (-1, 1), (1, -1))


def drop_point(index: int, goal_min, goal_max, pattern: str) -> tuple[float, float]:
    """Where to release can ``index`` over the bin: its centre, or a per-can quadrant of the opening."""
    cx, cy = (goal_min[0] + goal_max[0]) / 2, (goal_min[1] + goal_max[1]) / 2
    if pattern == "center":
        return float(cx), float(cy)
    sx, sy = DROP_PATTERN[index % len(DROP_PATTERN)]
    hx, hy = (goal_max[0] - goal_min[0]) / 2, (goal_max[1] - goal_min[1]) / 2
    return float(cx + sx * DROP_SPREAD * hx), float(cy + sy * DROP_SPREAD * hy)


def review_view(points, desk_top: float, scale: float = 1.0) -> tuple[list[float], list[float]]:
    """Eye and look-at point framing the robot, the cans and the bin, with headroom for the raised arm."""
    xy = [sum(float(p[0]) for p in points) / len(points), sum(float(p[1]) for p in points) / len(points)]
    target = [xy[0], xy[1], desk_top + 0.3]
    return [t + o * scale for t, o in zip(target, REVIEW_OFFSET, strict=True)], target


def place_camera(stage, path: str, eye, target, up=(0.0, 0.0, 1.0), focal_length: float = 24.0):
    """Define (or move) a USD camera at ``eye`` looking at ``target``."""
    from pxr import Gf, UsdGeom

    camera = UsdGeom.Camera.Define(stage, path)
    camera.CreateFocalLengthAttr(focal_length)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100))
    xformable = UsdGeom.Xformable(camera)
    ops = xformable.GetOrderedXformOps()
    op = ops[0] if ops else xformable.AddTransformOp()
    op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(*up)).GetInverse())
    return camera


def set_review_blueprint(run: antioch.ScenarioRun, can_count: int, mobile: bool = False) -> None:
    """Rerun layout: the review camera beside can heights, hand position and gripper opening."""
    import rerun.blueprint as rrb

    run.set_blueprint(
        rrb.Blueprint(
            rrb.Horizontal(
                rrb.Vertical(
                    rrb.Spatial2DView(origin="/desk/camera/review", name="Review camera"),
                    rrb.TextLogView(origin="/desk/task", name="Phases"),
                    row_shares=[3, 1],
                ),
                rrb.Vertical(
                    rrb.TimeSeriesView(origin="/desk/cans", name=f"Can heights above desk ({can_count})"),
                    rrb.TimeSeriesView(origin="/desk/hand", name="Hand position"),
                    rrb.TimeSeriesView(origin="/desk/gripper", name="Gripper opening"),
                    *([rrb.TimeSeriesView(origin="/desk/base", name="Base x, y, yaw")] if mobile else []),
                ),
                column_shares=[3, 2],
            ),
            rrb.TimePanel(timeline="sim_time"),
        )
    )


def capture_images(run: antioch.ScenarioRun, output, eye, target) -> None:
    """Save a perspective and a top-down PNG of the final state; never fails the task."""
    import numpy as np
    import omni.replicator.core as rep
    from PIL import Image
    from pxr import Gf, UsdGeom

    world = antioch.world()
    stage = antioch.stage()
    world.pause()
    rep.orchestrator.set_capture_on_play(False)
    camera = UsdGeom.Camera.Define(stage, "/World/StillCamera")
    camera.CreateFocalLengthAttr(REVIEW_FOCAL_MM)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100))
    camera_op = UsdGeom.Xformable(camera).AddTransformOp()
    product = rep.create.render_product(str(camera.GetPath()), (960, 720))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
    rgb.attach([product])
    tx, ty, tz = target
    views = {
        "perspective": (list(eye), Gf.Vec3d(0, 0, 1)),
        "top": ([tx, ty, tz + 2.2], Gf.Vec3d(0, 1, 0)),
    }
    try:
        for name, (view_eye, up) in views.items():
            camera_op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*view_eye), Gf.Vec3d(tx, ty, tz), up).GetInverse())
            frame = None
            for _ in range(3):
                world.render()
                rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=True)
                array = np.asarray(rgb.get_data())
                if array.ndim == 3 and array.shape[-1] >= 3 and array.size:
                    frame = array[..., :3].copy()
            if frame is not None:
                path = output / f"{name}.png"
                Image.fromarray(frame.astype("uint8")).save(path)
                run.add_artifact(path, description=f"Final state, {name} view")
    finally:
        rgb.detach([product])
        product.destroy()


@antioch.scenario(
    tags=["desk-eval"],
    config=antioch.SimulationConfig(physics_dt=1 / 60, render_dt=1 / 60, extensions=(FRANKA_EXTENSION,)),
)
def clear_desk(
    run: antioch.ScenarioRun,
    scene_asset: str = "desk-eval/simple-desk",
    scene_version: str = "",
    seed: int = 1,
    xy_jitter_m: float = antioch.param(0.0, ge=0.0, le=0.05, description="Uniform XY noise on each can"),
    drop_pattern: Literal["spread", "center"] = "spread",
) -> None:
    """Pick every can off the desk and drop it in the bin; record why each can was or wasn't cleared."""
    import json
    import time
    from pathlib import Path

    import numpy as np
    import rerun as rr
    from isaacsim.core.experimental.prims import RigidPrim
    from isaacsim.robot.experimental.manipulators.examples.franka import Franka
    from pxr import Gf, UsdGeom, UsdLux

    world = antioch.world()
    stage = antioch.stage()
    antioch.load_asset(scene_asset, prim_path="/World/Scene", version=scene_version or None)
    world.scene.add_ground_plane()
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(1500)

    task = discover(stage, "/World/Scene")
    run.check("scene follows the task contract", bool(task["targets"]), detail=json.dumps(task))
    if not task["targets"]:
        return
    desk_top = task["support_top_z"]

    rng = np.random.default_rng(seed)
    for path in task["targets"]:
        if xy_jitter_m > 0:
            op = UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()[0]
            x, y, z = op.Get()
            dx, dy = rng.uniform(-xy_jitter_m, xy_jitter_m, size=2)
            op.Set(Gf.Vec3d(x + dx, y + dy, z))

    robot = Franka(robot_path="/World/robot", create_robot=True)
    robot.set_world_poses(positions=task["mount"], orientations=[1.0, 0.0, 0.0, 0.0])
    cans = RigidPrim(paths=task["targets"])
    world.reset()
    robot.reset_to_default_pose()

    goal_min = np.asarray(task["goal_min"])
    goal_max = np.asarray(task["goal_max"])
    goal_center = (goal_min + goal_max) / 2
    down = robot.get_downward_orientation()

    # Evidence: an MP4 from a fixed review camera at true sim speed, plus a Rerun timeline (camera
    # frames at 10 Hz, can heights, hand position, gripper opening, phase log). Neither may change
    # the verdict. The engine image's runtime predates run.record_video, so we encode with ffmpeg.
    eye, look_at = review_view([task["mount"], goal_center, *cans.get_world_poses()[0].numpy()], desk_top)
    place_camera(stage, "/World/ReviewCamera", eye, look_at, focal_length=REVIEW_FOCAL_MM)
    output = Path("outputs/clear-desk")
    output.mkdir(parents=True, exist_ok=True)
    review_rgb = review_product = video = None
    try:
        import omni.replicator.core as rep

        review_product = rep.create.render_product("/World/ReviewCamera", VIDEO_SIZE, force_new=True)
        review_rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        review_rgb.attach([review_product])
        set_review_blueprint(run, len(task["targets"]))
    except Exception as exc:  # noqa: BLE001
        run.add_result("telemetry_camera_error", repr(exc))
        review_rgb = None
    if review_rgb is not None:
        try:
            video = SimTimeVideo(output, VIDEO_SIZE, fps=60 / VIDEO_EVERY)
        except Exception as exc:  # noqa: BLE001
            run.add_result("video_error", repr(exc))

    def can_poses():
        positions, orientations = cans.get_world_poses()
        return positions.numpy(), orientations.numpy()

    start_positions, _ = can_poses()
    records = []
    trajectory = []
    step = 0
    error = None
    last_phase = None
    contacts: dict[str, dict] = {}  # "<object>~<clutter>" -> first time they met (proxy)
    landed: dict[int, bool] = {}  # can -> over the bin right after its own drop
    displaced: dict[int, dict] = {}  # can -> when and by what it left the bin afterwards

    def over_bin(pos, height: float) -> bool:
        """XY inside the opening and no more than one can height above the rim (stacked or perched counts)."""
        return bool(np.all(pos[:2] >= goal_min[:2]) and np.all(pos[:2] <= goal_max[:2]) and pos[2] <= goal_max[2] + height)
    wall_start = time.monotonic()

    def advance(phase: str, index: int) -> None:
        nonlocal step, last_phase, video
        world.step(render=True)  # rendering every step feeds the video and the review frames
        step += 1
        if (phase, index) != last_phase:
            label = f"can {index}: {phase}" if index >= 0 else phase
            logger.value("task/phase", rr.TextLog(label))
            last_phase = (phase, index)
        frame = None
        if review_rgb is not None and step % VIDEO_EVERY == 0:
            data = np.asarray(review_rgb.get_data())
            if data.ndim == 3 and data.shape[-1] >= 3 and data.size:
                frame = np.ascontiguousarray(data[..., :3], dtype=np.uint8)
                if video is not None:
                    try:
                        video.write(frame)
                    except Exception as exc:  # noqa: BLE001 - a broken encoder must not stop the task
                        run.add_result("video_error", repr(exc))
                        video = None
        if step % SAMPLE_EVERY == 0:
            positions, _ = can_poses()
            for j, was_over in landed.items():
                if was_over and j not in displaced and not over_bin(positions[j], task["target_heights"][j]):
                    displaced[j] = {"t": round(step / 60, 2), "while_can": index, "phase": phase}
                    logger.value("task/phase", rr.TextLog(f"can {j} left the bin (during can {index}: {phase})"))
            dofs, hand, _ = robot.get_current_state()
            hand = np.asarray(hand).reshape(-1)[:3]
            dofs = np.asarray(dofs).reshape(-1)
            for key in clutter_contacts(task, hand, positions, contacts, step / 60, index, phase):
                logger.value("task/phase", rr.TextLog(f"clutter contact (proxy): {key}"))
            for j, pos in enumerate(positions):
                logger.scalar(f"cans/can_{j}", float(pos[2] - desk_top))
            for axis, value in zip("xyz", hand, strict=True):
                logger.scalar(f"hand/{axis}", float(value))
            if dofs.size >= 9:
                logger.scalar("gripper/opening_m", float(dofs[7] + dofs[8]))
            if frame is not None:
                logger.image("camera/review", frame, max_width=640)
            trajectory.append(
                {
                    "t": round(step / 60, 3),
                    "can": index,
                    "phase": phase,
                    "hand": hand.round(4).tolist(),
                    "cans": positions.round(4).tolist(),
                }
            )

    try:
        for i, path in enumerate(task["targets"]):
            height = task["target_heights"][i]
            record = {"can": i, "path": path, "start_m": start_positions[i].round(4).tolist()}
            max_z = float(start_positions[i][2])
            for phase, budget in PHASES:
                for _ in range(budget):
                    run.raise_if_cancelled()
                    positions, orientations = can_poses()
                    can_pos = positions[i]
                    max_z = max(max_z, float(can_pos[2]))
                    top = can_pos[2] + height / 2
                    grip_hand_z = top - GRIP_BELOW_TOP_M + HAND_TO_FINGERTIP_M
                    release_hand_z = goal_max[2] + RELEASE_ABOVE_RIM_M + height - GRIP_BELOW_TOP_M + HAND_TO_FINGERTIP_M
                    if phase == "above":
                        target = [can_pos[0], can_pos[1], grip_hand_z + CLEARANCE_M]
                    elif phase == "descend":
                        target = [can_pos[0], can_pos[1], grip_hand_z]
                    elif phase == "lift":
                        carry_path = (record["grasp_xy"], drop_point(i, goal_min, goal_max, drop_pattern))
                        lift_z = max(
                            desk_top + height + HAND_TO_FINGERTIP_M + CLEARANCE_M,
                            clutter_safe_hand_z(task, height, carry_path),
                        )
                        target = [record["grasp_xy"][0], record["grasp_xy"][1], lift_z]
                    elif phase == "carry":
                        carry_path = (record["grasp_xy"], drop_point(i, goal_min, goal_max, drop_pattern))
                        carry_hand_z = max(release_hand_z, clutter_safe_hand_z(task, height, carry_path))
                        target = [*drop_point(i, goal_min, goal_max, drop_pattern), carry_hand_z]
                    elif phase in ("lower", "release"):
                        target = [*drop_point(i, goal_min, goal_max, drop_pattern), release_hand_z]
                    elif phase == "retreat":
                        target = [*drop_point(i, goal_min, goal_max, drop_pattern), release_hand_z + 0.1]
                    else:
                        target = None
                    if phase == "close" and "tilt_at_grasp_deg" not in record:
                        record["tilt_at_grasp_deg"] = round(tilt_deg(orientations[i]), 1)
                        record["grasp_xy"] = can_pos[:2].round(4).tolist()
                    if phase == "close":
                        robot.close_gripper()
                    elif phase == "release":
                        if "z_at_release_m" not in record:
                            record["z_at_release_m"] = round(float(can_pos[2]), 4)
                        robot.open_gripper()
                    if target is not None:
                        robot.set_end_effector_pose(position=np.asarray(target), orientation=down)
                    advance(phase, i)
            record["max_lift_m"] = round(max_z - float(start_positions[i][2]), 4)
            positions, _ = can_poses()
            landed[i] = over_bin(positions[i], height)
            record["landed_over_bin"] = landed[i]
            record["z_after_drop_m"] = round(float(positions[i][2]), 4)
            records.append(record)
        for _ in range(60):
            advance("settle", -1)
    except Exception as exc:  # noqa: BLE001 - a crash is a result worth recording, not a lost run
        error = repr(exc)
    wall_seconds = time.monotonic() - wall_start
    if video is not None:
        try:
            frames = video.close()
            run.add_artifact(video.path, description=f"Review camera, {frames} frames at sim speed")
            run.add_result("video_frames", frames)
        except Exception as exc:  # noqa: BLE001
            run.add_result("video_error", repr(exc))
    if review_rgb is not None:
        try:
            review_rgb.detach([review_product])
            review_product.destroy()
        except Exception:  # noqa: BLE001, S110 - cleanup only
            pass

    final_positions, final_orientations = can_poses()
    cleared = 0
    for i, path in enumerate(task["targets"]):
        record = records[i] if i < len(records) else {"can": i, "path": path}
        if i >= len(records):
            records.append(record)
        pos = final_positions[i]
        in_bin = bool(np.all(pos >= goal_min) and np.all(pos <= goal_max))
        fell_off = bool(pos[2] < desk_top - 0.05)
        lifted = record.get("max_lift_m", 0.0) > 0.05
        held_at_release = record.get("z_at_release_m", 0.0) > desk_top + 0.1
        perched = bool(
            np.all(pos[:2] >= goal_min[:2]) and np.all(pos[:2] <= goal_max[:2]) and pos[2] > goal_max[2]
        )
        if in_bin:
            reason = "none"
        elif i in displaced:
            reason = "displaced"
            record["displaced"] = displaced[i]
        elif perched:
            reason = "perched"
        elif fell_off:
            reason = "fell_off"
        elif record.get("tilt_at_grasp_deg", 0.0) > 45:
            reason = "tipped"
        elif not lifted:
            reason = "not_lifted"
        elif held_at_release:
            reason = "missed_bin"
        else:
            reason = "dropped"
        record.update(
            {
                "final_m": pos.round(4).tolist(),
                "final_tilt_deg": round(tilt_deg(final_orientations[i]), 1),
                "in_bin": in_bin,
                "lifted": lifted,
                "fell_off": fell_off,
                "failure_reason": reason,
            }
        )
        cleared += in_bin
        detail = reason
        if i in displaced:
            d = displaced[i]
            detail = f"displaced at t={d['t']} s while handling can {d['while_can']} ({d['phase']})"
        run.check(f"can_{i} in bin", in_bin, detail=detail)
    run.check("controller ran without exceptions", error is None, detail=str(error))
    run.check("no clutter contact (proxy)", not contacts, detail=json.dumps(contacts) if contacts else "none")
    run.check("all cans cleared", cleared == len(task["targets"]), detail=f"{cleared}/{len(task['targets'])}")

    (output / "trajectory.json").write_text(json.dumps({"task": task, "samples": trajectory}))
    run.add_artifact(output / "trajectory.json", description="Hand and can positions at 10 Hz, by phase")
    run.add_results(
        {
            "scene_asset": scene_asset,
            "scene_version": scene_version,
            "seed": seed,
            "xy_jitter_m": xy_jitter_m,
            "drop_pattern": drop_pattern,
            "clutter": [box["name"] for box in task["clutter"]],
            "clutter_contacts": contacts,
            "cans_total": len(task["targets"]),
            "cans_cleared": cleared,
            "sim_seconds": round(step / 60, 2),
            "wall_seconds": round(wall_seconds, 2),
            "realtime_factor": round(step / 60 / wall_seconds, 3) if wall_seconds > 0 else None,
            "error": error,
            "cans": records,
        }
    )
    try:
        capture_images(run, output, eye, look_at)
    except Exception as exc:  # noqa: BLE001 - evidence capture must not change the verdict
        run.add_result("capture_error", repr(exc))


# ── Mobile manipulator: Ridgeback + Franka carries each can to a bin anywhere in the room ──────────

RIDGEBACK_FRANKA_USD = "/Isaac/Robots/Clearpath/RidgebackFranka/ridgeback_franka.usd"
BASE_DOFS = ("dummy_base_prismatic_x_joint", "dummy_base_prismatic_y_joint", "dummy_base_revolute_z_joint")
ARM_DOFS = tuple(f"panda_joint{i}" for i in range(1, 8))
FINGER_DOFS = ("panda_finger_joint1", "panda_finger_joint2")
FRANKA_USD = "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"


class BaseGeometry:
    """Footprint and arm mount of a mobile base (metres, base frame: x forward)."""

    def __init__(
        self, arm_forward: float, arm_height: float, half_length: float, half_width: float, radius: float,
        round_base: bool = False,
    ):
        self.arm_forward, self.arm_height = arm_forward, arm_height
        self.half_length, self.half_width, self.radius = half_length, half_width, radius
        self.round_base = round_base


# Ridgeback numbers measured by sim/mobile_probe.py on Isaac 6.0.1. The compact base is our own
# simple stand-in: a 0.56 m round base (Fetch/TIAGo-sized footprint, fits an 80 cm doorway).
COMPACT_BASE_RADIUS_M = 0.28
COMPACT_SHELL_TOP_M = 0.30  # top of the base shell
COMPACT_BASE_HEIGHT_M = 0.38  # top of the arm column, where the Franka flange sits
GEOMETRY = {
    "ridgeback_franka": BaseGeometry(0.30, 0.28, 0.47, 0.40, 0.62),
    "compact_franka": BaseGeometry(
        0.10, COMPACT_BASE_HEIGHT_M, COMPACT_BASE_RADIUS_M, COMPACT_BASE_RADIUS_M, 0.30, round_base=True
    ),
}
RIDGEBACK = GEOMETRY["ridgeback_franka"]
ROUTE_MARGIN_M = 0.08  # extra clearance when routing around obstacles
APPROACH_GAP_M = 0.05  # base front to desk edge / bin wall when parked
BASE_SPEED_M_S = 0.4
BASE_YAW_RATE = 0.8  # rad/s
STOW_FORWARD_M = 0.30  # carry the can this far ahead of the arm mount while driving
FINGERS_OPEN = (0.04, 0.04)
FINGERS_CLOSED = (0.0, 0.0)
# The Ridgeback asset drives its fingers at k=1e7 with a 1200 N limit, which crushes a 15 g can in the
# solver and launches it. Use the standalone franka.usd finger drive instead (k=400, d=80, 7.2 N).
FINGER_STIFFNESS, FINGER_DAMPING, FINGER_MAX_FORCE = 400.0, 80.0, 7.2
ARM_SETTLE_FRACTION = 0.3  # last share of each arm move spent holding the final target

MOBILE_PHASES = (("above", 90), ("descend", 60), ("close", 30), ("lift", 60), ("stow", 60))
DROP_PHASES = (("over_bin", 90), ("release", 30), ("retreat", 40), ("stow", 50))


def quat_mul(a, b):
    import numpy as np

    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def yaw_down_quat(yaw: float):
    """Top-down gripper orientation turned with the base, so the wrist stays near its home angle."""
    import math

    return quat_mul((math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)), (0.0, 1.0, 0.0, 0.0))


def dls_step(jacobian, pos, quat, goal_pos, goal_quat, damping: float = 0.05):
    """Damped least-squares joint deltas for the given Jacobian columns (6 x n) toward a goal pose."""
    import numpy as np

    q_err = quat_mul(np.asarray(goal_quat), np.asarray(quat) * np.array([1, -1, -1, -1]))
    error = np.concatenate([np.asarray(goal_pos) - np.asarray(pos), q_err[1:] * np.sign(q_err[0])])
    jt = jacobian.T
    return jt @ np.linalg.solve(jacobian @ jt + np.eye(6) * damping**2, error)


def wrap_angle(a: float) -> float:
    import math

    return (a + math.pi) % (2 * math.pi) - math.pi


def inside_rect(p, rect, eps: float = 1e-6) -> bool:
    xmin, ymin, xmax, ymax = rect
    return xmin + eps < p[0] < xmax - eps and ymin + eps < p[1] < ymax - eps


def segment_clear(a, b, rects, step: float = 0.02) -> bool:
    import math

    n = max(2, int(math.dist(a, b) / step) + 1)
    for k in range(n + 1):
        t = k / n
        point = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
        if any(inside_rect(point, r) for r in rects):
            return False
    return True


def plan_route(a, b, rects) -> tuple[list[tuple[float, float]], bool]:
    """Shortest path from a to b around axis-aligned rectangles (visibility graph over their corners).

    Returns the waypoints after ``a`` and whether a collision-free route was found.
    """
    import heapq
    import math

    nodes = [tuple(a), tuple(b)]
    for xmin, ymin, xmax, ymax in rects:
        for x, y in ((xmin - 0.02, ymin - 0.02), (xmax + 0.02, ymin - 0.02), (xmax + 0.02, ymax + 0.02), (xmin - 0.02, ymax + 0.02)):
            if not any(inside_rect((x, y), r) for r in rects):
                nodes.append((x, y))
    best = {0: 0.0}
    previous: dict[int, int] = {}
    queue = [(0.0, 0)]
    while queue:
        cost, i = heapq.heappop(queue)
        if i == 1:
            break
        if cost > best.get(i, math.inf):
            continue
        for j in range(len(nodes)):
            if j != i and segment_clear(nodes[i], nodes[j], rects):
                new = cost + math.dist(nodes[i], nodes[j])
                if new < best.get(j, math.inf):
                    best[j], previous[j] = new, i
                    heapq.heappush(queue, (new, j))
    if 1 not in previous:
        return [tuple(b)], False
    path, node = [], 1
    while node != 0:
        path.append(nodes[node])
        node = previous[node]
    return path[::-1], True


def footprint_gap(base_xy, yaw: float, rect, geom: BaseGeometry = RIDGEBACK) -> float:
    """Clearance between the base footprint's bounding box and a rectangle (a proxy, not measured contact)."""
    import math

    xmin, ymin, xmax, ymax = rect
    if geom.round_base:  # exact for a round footprint: centre-to-rectangle distance minus the radius
        dx = max(xmin - base_xy[0], 0.0, base_xy[0] - xmax)
        dy = max(ymin - base_xy[1], 0.0, base_xy[1] - ymax)
        return math.hypot(dx, dy) - geom.half_length
    hx = abs(math.cos(yaw)) * geom.half_length + abs(math.sin(yaw)) * geom.half_width
    hy = abs(math.sin(yaw)) * geom.half_length + abs(math.cos(yaw)) * geom.half_width
    gx = max(xmin - (base_xy[0] + hx), (base_xy[0] - hx) - xmax)
    gy = max(ymin - (base_xy[1] + hy), (base_xy[1] - hy) - ymax)
    if gx > 0 and gy > 0:
        return math.hypot(gx, gy)
    return max(gx, gy)


def desk_approach(can_xy, desk_rect, geom: BaseGeometry = RIDGEBACK):
    """Park square-on to the desk edge nearest the can, arm facing it. Returns (pre, pose, yaw, edge)."""
    import math

    xmin, ymin, xmax, ymax = desk_rect
    cx, cy = can_xy
    edges = {
        "x-": (cx - xmin, (xmin, cy), (-1.0, 0.0)),
        "x+": (xmax - cx, (xmax, cy), (1.0, 0.0)),
        "y-": (cy - ymin, (cx, ymin), (0.0, -1.0)),
        "y+": (ymax - cy, (cx, ymax), (0.0, 1.0)),
    }
    name = min(edges, key=lambda k: edges[k][0])
    _, (ex, ey), (nx, ny) = edges[name]
    park = geom.half_length + APPROACH_GAP_M
    clear = geom.radius + ROUTE_MARGIN_M + 0.03
    yaw = math.atan2(-ny, -nx)
    return (ex + nx * clear, ey + ny * clear), (ex + nx * park, ey + ny * park), yaw, name


def bin_approach(bin_center, bin_half, from_xy, desk_rect, keep_out=(), geom: BaseGeometry = RIDGEBACK):
    """Park facing the bin from the side nearest ``from_xy``, keeping the base clear of the desk.

    ``keep_out`` are inflated obstacle rectangles the pre-approach point must lie outside, so a route exists.
    """
    import math

    reach = max(bin_half) + APPROACH_GAP_M + geom.half_length
    clear = math.sqrt(2) * (max(bin_half) + geom.radius + ROUTE_MARGIN_M) + 0.03
    base = math.atan2(from_xy[1] - bin_center[1], from_xy[0] - bin_center[0])
    for offset in (0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, math.pi):
        a = base + offset
        d = (math.cos(a), math.sin(a))
        pose = (bin_center[0] + d[0] * reach, bin_center[1] + d[1] * reach)
        pre = (bin_center[0] + d[0] * clear, bin_center[1] + d[1] * clear)
        yaw = math.atan2(-d[1], -d[0])
        if (
            footprint_gap(pose, yaw, desk_rect, geom) > 0.1
            and footprint_gap(pre, yaw, desk_rect, geom) > 0.1
            and not any(inside_rect(pre, r) for r in keep_out)
        ):
            return pre, pose, yaw
    return pre, pose, yaw


def build_compact_franka(stage, path: str = "/World/robot") -> None:
    """A simple fake mobile manipulator: a round base on virtual x, y, yaw joints with a Franka on top.

    Joint names match the Ridgeback's, so the same controller drives either robot. It looks like a
    compact indoor AMR (shell, bumper, drive wheels, casters, lidar, depth camera, arm column), but the
    wheels are visual only: the base slides on the virtual joints, and only the shell collides.
    """
    from isaacsim.storage.native import get_assets_root_path
    from pxr import Gf, UsdGeom, UsdPhysics

    r, h = COMPACT_BASE_RADIUS_M, COMPACT_BASE_HEIGHT_M
    root = UsdGeom.Xform.Define(stage, path)
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())

    def link(name: str, mass: float):
        xf = UsdGeom.Xform.Define(stage, f"{path}/{name}")
        UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
        mass_api = UsdPhysics.MassAPI.Apply(xf.GetPrim())
        mass_api.CreateMassAttr(mass)
        mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(0.01 * mass, 0.01 * mass, 0.01 * mass))
        return xf

    # PhysX articulations can only be fixed or free at the root, so (like the Ridgeback asset) a world
    # link is fixed to the world and the virtual planar joints hang off it.
    link("world", 1.0)
    anchor = UsdPhysics.FixedJoint.Define(stage, f"{path}/world_fixed_joint")
    anchor.CreateBody1Rel().SetTargets([f"{path}/world"])
    link("dummy_base_x", 1.0)
    link("dummy_base_y", 1.0)
    link("base_link", 30.0)

    def part(name: str, shape: str, size, center, color, axis: str = "Z", collide: bool = False):
        """One visual piece of the base (only the main shell collides)."""
        prim_path = f"{path}/base_link/{name}"
        if shape == "cylinder":
            geom = UsdGeom.Cylinder.Define(stage, prim_path)
            geom.CreateRadiusAttr(size[0])
            geom.CreateHeightAttr(size[1])
            geom.CreateAxisAttr(axis)
            UsdGeom.Xformable(geom).AddTranslateOp().Set(Gf.Vec3d(*center))
        elif shape == "sphere":
            geom = UsdGeom.Sphere.Define(stage, prim_path)
            geom.CreateRadiusAttr(size[0])
            UsdGeom.Xformable(geom).AddTranslateOp().Set(Gf.Vec3d(*center))
        else:
            geom = UsdGeom.Cube.Define(stage, prim_path)
            geom.CreateSizeAttr(1.0)
            xf = UsdGeom.Xformable(geom)
            xf.AddTranslateOp().Set(Gf.Vec3d(*center))
            xf.AddScaleOp().Set(Gf.Vec3f(*size))
        geom.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        if collide:
            UsdPhysics.CollisionAPI.Apply(geom.GetPrim())

    deck = COMPACT_SHELL_TOP_M
    charcoal, rubber, deck_grey = (0.13, 0.14, 0.16), (0.04, 0.04, 0.045), (0.78, 0.8, 0.82)
    # Shell: raised 4 cm so the drive wheels and casters show underneath, the only collider.
    part("shell", "cylinder", (r, deck - 0.04), (0, 0, 0.04 + (deck - 0.04) / 2), charcoal, collide=True)
    part("bumper", "cylinder", (r + 0.01, 0.045), (0, 0, 0.075), rubber)
    part("status_ring", "cylinder", (r + 0.003, 0.012), (0, 0, deck - 0.03), (0.1, 0.75, 0.7))
    part("deck", "cylinder", (r - 0.012, 0.012), (0, 0, deck + 0.006), deck_grey)
    for side, y in (("left", 0.2), ("right", -0.2)):
        part(f"wheel_{side}", "cylinder", (0.07, 0.035), (0, y, 0.07), rubber, axis="Y")
        part(f"hub_{side}", "cylinder", (0.035, 0.037), (0, y, 0.07), (0.55, 0.57, 0.6), axis="Y")
    for name, x in (("caster_front", 0.19), ("caster_rear", -0.19)):
        part(name, "sphere", (0.025,), (x, 0, 0.025), (0.3, 0.31, 0.33))
    part("lidar", "cylinder", (0.035, 0.045), (-0.17, 0, deck + 0.012 + 0.0225), rubber)
    part("lidar_window", "cylinder", (0.036, 0.012), (-0.17, 0, deck + 0.03), (0.2, 0.35, 0.45))
    part("depth_camera", "cube", (0.025, 0.09, 0.025), (r - 0.03, 0, deck - 0.055), rubber)
    # Arm column: a short riser that carries the Franka base flange.
    column_h = COMPACT_BASE_HEIGHT_M - deck - 0.012
    part("arm_column", "cylinder", (0.085, column_h), (GEOMETRY["compact_franka"].arm_forward, 0, deck + 0.012 + column_h / 2), deck_grey)

    def drive(joint_prim, kind: str) -> None:
        api = UsdPhysics.DriveAPI.Apply(joint_prim, kind)
        api.CreateStiffnessAttr(1e6)
        api.CreateDampingAttr(1e5)
        api.CreateMaxForceAttr(1e6)

    jx = UsdPhysics.PrismaticJoint.Define(stage, f"{path}/dummy_base_prismatic_x_joint")
    jx.CreateAxisAttr("X")
    jx.CreateBody0Rel().SetTargets([f"{path}/world"])
    jx.CreateBody1Rel().SetTargets([f"{path}/dummy_base_x"])
    drive(jx.GetPrim(), "linear")
    jy = UsdPhysics.PrismaticJoint.Define(stage, f"{path}/dummy_base_prismatic_y_joint")
    jy.CreateAxisAttr("Y")
    jy.CreateBody0Rel().SetTargets([f"{path}/dummy_base_x"])
    jy.CreateBody1Rel().SetTargets([f"{path}/dummy_base_y"])
    drive(jy.GetPrim(), "linear")
    jz = UsdPhysics.RevoluteJoint.Define(stage, f"{path}/dummy_base_revolute_z_joint")
    jz.CreateAxisAttr("Z")
    jz.CreateBody0Rel().SetTargets([f"{path}/dummy_base_y"])
    jz.CreateBody1Rel().SetTargets([f"{path}/base_link"])
    drive(jz.GetPrim(), "angular")

    # Bolt NVIDIA's Franka on top: drop its own articulation root and re-point its world joint at the base.
    arm_path = f"{path}/arm"
    arm = stage.DefinePrim(arm_path, "Xform")
    arm.GetReferences().AddReference(get_assets_root_path() + FRANKA_USD)
    for variant_set, choice in (("Gripper", "AlternateFinger"), ("Mesh", "Performance")):
        if arm.GetVariantSets().HasVariantSet(variant_set):
            arm.GetVariantSets().GetVariantSet(variant_set).SetVariantSelection(choice)
    arm_xf = UsdGeom.Xformable(arm)
    existing = {op.GetOpName(): op for op in arm_xf.GetOrderedXformOps()}
    translate = existing.get("xformOp:translate") or arm_xf.AddTranslateOp()
    translate.Set(Gf.Vec3d(GEOMETRY["compact_franka"].arm_forward, 0, h))
    arm.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    # franka.usd's rootJoint is a generic D6 joint that would leave the arm loose on the base once
    # re-targeted, so switch it off and bolt panda_link0 to the column with a real fixed joint.
    stage.GetPrimAtPath(f"{arm_path}/rootJoint").SetActive(False)
    mount = UsdPhysics.FixedJoint.Define(stage, f"{path}/arm_mount_joint")
    mount.CreateBody0Rel().SetTargets([f"{path}/base_link"])
    mount.CreateBody1Rel().SetTargets([f"{arm_path}/panda_link0"])
    mount.CreateLocalPos0Attr().Set(Gf.Vec3f(GEOMETRY["compact_franka"].arm_forward, 0, h))
    mount.CreateLocalPos1Attr().Set(Gf.Vec3f(0, 0, 0))


def anchor_robot(stage, root_path: str, xy) -> bool:
    """Spawn the mobile robot at ``xy`` instead of the world origin (which is the desk centre).

    Finds the joint that pins the articulation to the world (no body0), moves its world-side anchor to ``xy``
    and translates the robot prim there too, so the first physics step does not start inside the desk.
    Base joint positions then count from ``xy``. Returns False (robot stays at the origin) if no such joint.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    anchors = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            if not joint.GetBody0Rel().GetTargets() and joint.GetBody1Rel().GetTargets():
                anchors.append(joint)
    if len(anchors) != 1:
        return False
    joint = anchors[0]
    pos = joint.GetLocalPos0Attr().Get() or Gf.Vec3f(0, 0, 0)
    joint.GetLocalPos0Attr().Set(Gf.Vec3f(pos[0] + float(xy[0]), pos[1] + float(xy[1]), pos[2]))
    xformable = UsdGeom.Xformable(stage.GetPrimAtPath(root_path))
    ops = {op.GetOpName(): op for op in xformable.GetOrderedXformOps()}
    translate = ops.get("xformOp:translate") or xformable.AddTranslateOp()
    translate.Set(Gf.Vec3d(float(xy[0]), float(xy[1]), 0.0))
    return True


@antioch.scenario(
    tags=["desk-eval", "mobile"],
    config=antioch.SimulationConfig(physics_dt=1 / 60, render_dt=1 / 60),
)
def clear_desk_mobile(
    run: antioch.ScenarioRun,
    scene_asset: str = "desk-eval/mobile-desk",
    scene_version: str = "",
    seed: int = 1,
    xy_jitter_m: float = antioch.param(0.0, ge=0.0, le=0.05, description="Uniform XY noise on each can"),
    drop_pattern: Literal["spread", "center"] = "spread",
) -> None:
    """A Ridgeback + Franka drives to each can, picks it from the nearest desk edge and carries it to the bin."""
    import json
    import math
    import time
    from pathlib import Path

    import numpy as np
    import rerun as rr
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.storage.native import get_assets_root_path
    from pxr import Gf, UsdGeom, UsdLux

    world = antioch.world()
    stage = antioch.stage()
    antioch.load_asset(scene_asset, prim_path="/World/Scene", version=scene_version or None)
    world.scene.add_ground_plane()
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(1500)

    task = discover(stage, "/World/Scene")
    run.check("scene follows the task contract", bool(task["targets"]), detail=json.dumps(task))
    run.check("scene is for a mobile robot", task["robot_type"] in GEOMETRY, detail=task["robot_type"])
    if not task["targets"] or task["robot_type"] not in GEOMETRY:
        return
    geom = GEOMETRY[task["robot_type"]]
    desk_top = task["support_top_z"]
    desk_rect = (*task["support_min_xy"], *task["support_max_xy"])

    rng = np.random.default_rng(seed)
    for path in task["targets"]:
        if xy_jitter_m > 0:
            op = UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()[0]
            x, y, z = op.Get()
            dx, dy = rng.uniform(-xy_jitter_m, xy_jitter_m, size=2)
            op.Set(Gf.Vec3d(x + dx, y + dy, z))

    # The robot's pose lives in three virtual base joints, counted from where it is anchored (its start).
    if task["robot_type"] == "compact_franka":
        build_compact_franka(stage, "/World/robot")
        hand_path = "/World/robot/arm/panda_hand"
    else:
        stage.DefinePrim("/World/robot", "Xform").GetReferences().AddReference(
            get_assets_root_path() + RIDGEBACK_FRANKA_USD
        )
        hand_path = "/World/robot/panda_hand"
    anchored = anchor_robot(stage, "/World/robot", task["mount"][:2])
    run.add_result("robot_spawned_at_start", anchored)
    base_offset = np.array([task["mount"][0], task["mount"][1], 0.0]) if anchored else np.zeros(3)
    robot = Articulation("/World/robot")
    hand = RigidPrim(hand_path)
    cans = RigidPrim(paths=task["targets"])
    world.reset()

    names = list(robot.dof_names)
    run.add_result("dof_names", names)
    missing = [n for n in (*BASE_DOFS, *ARM_DOFS, *FINGER_DOFS) if n not in names]
    run.check("robot has base, arm and finger joints", not missing, detail=f"missing {missing}")
    if missing:
        run.add_result("link_names", list(robot.link_names))
        return
    base_idx = [names.index(n) for n in BASE_DOFS]
    arm_idx = [names.index(n) for n in ARM_DOFS]
    finger_idx = [names.index(n) for n in FINGER_DOFS]
    links = list(robot.link_names)
    hand_row = links.index("panda_hand") - (1 if robot.jacobian_matrix_shape[0] == len(links) - 1 else 0)
    robot.set_dof_gains(stiffnesses=[1e6] * 3, dampings=[1e5] * 3, dof_indices=base_idx)
    robot.set_dof_gains(stiffnesses=[FINGER_STIFFNESS] * 2, dampings=[FINGER_DAMPING] * 2, dof_indices=finger_idx)
    robot.set_dof_max_efforts([FINGER_MAX_FORCE] * 2, dof_indices=finger_idx)
    start = np.array([task["mount"][0], task["mount"][1], task["mount_yaw"]])
    robot.set_dof_positions(start - base_offset, dof_indices=base_idx)
    robot.set_dof_positions([0.012, -0.568, 0.0, -2.811, 0.0, 3.037, 0.741], dof_indices=arm_idx)  # Franka home
    robot.set_dof_position_targets([0.012, -0.568, 0.0, -2.811, 0.0, 3.037, 0.741], dof_indices=arm_idx)
    base_target = start.copy()
    fingers = FINGERS_OPEN

    goal_min = np.asarray(task["goal_min"])
    goal_max = np.asarray(task["goal_max"])
    goal_center = (goal_min + goal_max) / 2
    bin_half = ((goal_max[0] - goal_min[0]) / 2, (goal_max[1] - goal_min[1]) / 2)
    bin_rect = (goal_min[0], goal_min[1], goal_max[0], goal_max[1])
    inflate = geom.radius + ROUTE_MARGIN_M
    obstacles = [
        (desk_rect[0] - inflate, desk_rect[1] - inflate, desk_rect[2] + inflate, desk_rect[3] + inflate),
        (bin_rect[0] - inflate, bin_rect[1] - inflate, bin_rect[2] + inflate, bin_rect[3] + inflate),
        *[
            (b["min"][0] - inflate, b["min"][1] - inflate, b["max"][0] + inflate, b["max"][1] + inflate)
            for b in task["obstacles"]
        ],
    ]
    floor_obstacles = [(b["min"][0], b["min"][1], b["max"][0], b["max"][1]) for b in task["obstacles"]]

    def can_poses():
        positions, orientations = cans.get_world_poses()
        return positions.numpy(), orientations.numpy()

    start_positions, _ = can_poses()

    # Evidence: wide review camera, sim-speed video and a Rerun timeline (as in clear_desk).
    # Frame everywhere the base can park: the desk grown by the base clearance, the start, and the bin.
    grow = geom.radius + ROUTE_MARGIN_M
    corners = [(desk_rect[0] - grow, desk_rect[1] - grow), (desk_rect[2] + grow, desk_rect[3] + grow)]
    frame_points = [*corners, tuple(start[:2]), tuple(goal_center[:2])]
    spread = max(math.dist(p, np.mean(frame_points, axis=0)) for p in frame_points)
    eye, look_at = review_view(frame_points, 0.1, scale=max(1.0, (spread + 0.6) / 0.95))
    place_camera(stage, "/World/ReviewCamera", eye, look_at, focal_length=REVIEW_FOCAL_MM)
    output = Path("outputs/clear-desk-mobile")
    output.mkdir(parents=True, exist_ok=True)
    review_rgb = review_product = video = None
    try:
        import omni.replicator.core as rep

        review_product = rep.create.render_product("/World/ReviewCamera", VIDEO_SIZE, force_new=True)
        review_rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        review_rgb.attach([review_product])
        set_review_blueprint(run, len(task["targets"]), mobile=True)
    except Exception as exc:  # noqa: BLE001
        run.add_result("telemetry_camera_error", repr(exc))
        review_rgb = None
    if review_rgb is not None:
        try:
            video = SimTimeVideo(output, VIDEO_SIZE, fps=60 / VIDEO_EVERY)
        except Exception as exc:  # noqa: BLE001
            run.add_result("video_error", repr(exc))

    records = [{"can": i, "path": p, "start_m": start_positions[i].round(4).tolist()} for i, p in enumerate(task["targets"])]
    trajectory = []
    step = 0
    error = None
    last_phase = None
    landed: dict[int, bool] = {}
    displaced: dict[int, dict] = {}
    min_desk_gap = math.inf
    min_obstacle_gap = math.inf
    contacts: dict[str, dict] = {}
    route_failures = []
    wall_start = time.monotonic()

    def over_bin(pos, height: float) -> bool:
        return bool(np.all(pos[:2] >= goal_min[:2]) and np.all(pos[:2] <= goal_max[:2]) and pos[2] <= goal_max[2] + height)

    def advance(phase: str, index: int, arm_targets=None) -> None:
        nonlocal step, last_phase, video, min_desk_gap, min_obstacle_gap
        robot.set_dof_position_targets(base_target - base_offset, dof_indices=base_idx)
        robot.set_dof_position_targets(np.asarray(fingers), dof_indices=finger_idx)
        if arm_targets is not None:
            robot.set_dof_position_targets(arm_targets, dof_indices=arm_idx)
        world.step(render=True)
        step += 1
        q = robot.get_dof_positions().numpy()[0]
        base_world = q[base_idx] + base_offset
        min_desk_gap = min(min_desk_gap, footprint_gap(base_world[:2], float(base_world[2]), desk_rect, geom))
        for rect in floor_obstacles:
            min_obstacle_gap = min(min_obstacle_gap, footprint_gap(base_world[:2], float(base_world[2]), rect, geom))
        if (phase, index) != last_phase:
            logger.value("task/phase", rr.TextLog(f"can {index}: {phase}" if index >= 0 else phase))
            last_phase = (phase, index)
        frame = None
        if review_rgb is not None and step % VIDEO_EVERY == 0:
            data = np.asarray(review_rgb.get_data())
            if data.ndim == 3 and data.shape[-1] >= 3 and data.size:
                frame = np.ascontiguousarray(data[..., :3], dtype=np.uint8)
                if video is not None:
                    try:
                        video.write(frame)
                    except Exception as exc:  # noqa: BLE001
                        run.add_result("video_error", repr(exc))
                        video = None
        if step % SAMPLE_EVERY == 0:
            positions, _ = can_poses()
            hand_pos = hand.get_world_poses()[0].numpy()[0]
            for key in clutter_contacts(task, hand_pos, positions, contacts, step / 60, index, phase):
                logger.value("task/phase", rr.TextLog(f"clutter contact (proxy): {key}"))
            for j, was_over in landed.items():
                if was_over and j not in displaced and not over_bin(positions[j], task["target_heights"][j]):
                    displaced[j] = {"t": round(step / 60, 2), "while_can": index, "phase": phase}
                    logger.value("task/phase", rr.TextLog(f"can {j} left the bin (during can {index}: {phase})"))
            for j, pos in enumerate(positions):
                logger.scalar(f"cans/can_{j}", float(pos[2]))
            for axis, value in zip("xyz", hand_pos, strict=True):
                logger.scalar(f"hand/{axis}", float(value))
            for axis, value in zip(("x", "y", "yaw"), base_world, strict=True):
                logger.scalar(f"base/{axis}", float(value))
            logger.scalar("gripper/opening_m", float(q[finger_idx].sum()))
            if frame is not None:
                logger.image("camera/review", frame, max_width=640)
            trajectory.append(
                {
                    "t": round(step / 60, 3),
                    "can": index,
                    "phase": phase,
                    "base": base_world.round(4).tolist(),
                    "hand": hand_pos.round(4).tolist(),
                    "cans": positions.round(4).tolist(),
                }
            )

    def hold_arm() -> np.ndarray:
        return robot.get_dof_position_targets().numpy()[0][arm_idx]

    def drive(waypoints, yaw_goal: float, phase: str, index: int) -> None:
        """Move the base through waypoints at constant speed, turning toward yaw_goal along the way."""
        nonlocal base_target
        arm_hold = hold_arm()
        if abs(float(base_target[2])) > math.pi:
            # PhysX rejects revolute drive targets outside [-2π, 2π], and turns add up over a run. Shift the
            # yaw joint and its target by whole turns (the same pose) so every turn starts inside [-π, π].
            shift = wrap_angle(float(base_target[2])) - float(base_target[2])
            yaw_q = float(robot.get_dof_positions().numpy()[0][base_idx[2]])
            robot.set_dof_positions(np.array([yaw_q + shift]), dof_indices=[base_idx[2]])
            base_target = base_target + np.array([0.0, 0.0, shift])
            robot.set_dof_position_targets(base_target - base_offset, dof_indices=base_idx)
        points = [tuple(base_target[:2]), *[tuple(w) for w in waypoints]]
        total = sum(math.dist(points[k], points[k + 1]) for k in range(len(points) - 1))
        yaw0 = float(base_target[2])
        dyaw = wrap_angle(yaw_goal - yaw0)
        done = 0.0
        for k in range(len(points) - 1):
            a, b = np.array(points[k]), np.array(points[k + 1])
            length = float(np.linalg.norm(b - a))
            yaw_share = abs(dyaw) * (length / total if total > 1e-6 else 1.0)
            steps = max(1, math.ceil(max(length / BASE_SPEED_M_S, yaw_share / BASE_YAW_RATE) * 60))
            for s in range(1, steps + 1):
                run.raise_if_cancelled()
                t = s / steps
                frac = (done + length * t) / total if total > 1e-6 else t
                base_target = np.array([*(a + (b - a) * t), yaw0 + dyaw * frac])
                advance(phase, index, arm_hold)
            done += length
        for _ in range(20):  # settle
            advance(phase, index, arm_hold)

    def route_to(pre, pose, yaw_goal: float, phase: str, index: int) -> None:
        here = tuple(base_target[:2])
        path, ok = plan_route(here, pre, obstacles)
        if not ok:
            route_failures.append(
                {"can": index, "phase": phase, "from": [round(float(v), 3) for v in here], "to": [round(float(v), 3) for v in pre]}
            )
        drive([*path, pose], yaw_goal, phase, index)

    def arm_to(position, steps: int, phase: str, index: int) -> float:
        """Iterative DLS on the arm joints toward a top-down hand pose; returns the final position error.

        The Cartesian goal moves from the current hand position to ``position`` along a smoothstep ramp,
        then holds, so the very stiff arm drives never snap toward a distant target.
        """
        quat = yaw_down_quat(float(base_target[2]))
        origin = hand.get_world_poses()[0].numpy()[0]
        goal = np.asarray(position, dtype=float)
        ramp = max(1, int(steps * (1 - ARM_SETTLE_FRACTION)))
        for k in range(steps):
            run.raise_if_cancelled()
            t = min(1.0, (k + 1) / ramp)
            waypoint = origin + (goal - origin) * (t * t * (3 - 2 * t))
            q = robot.get_dof_positions().numpy()[0]
            jac = robot.get_jacobian_matrices().numpy()[0, hand_row][:, arm_idx]
            pos, cur = (a.numpy()[0] for a in hand.get_world_poses())
            advance(phase, index, q[arm_idx] + dls_step(jac, pos, cur, waypoint, quat))
        return float(np.linalg.norm(hand.get_world_poses()[0].numpy()[0] - np.asarray(position)))

    def stow_point(height_z: float):
        yaw = float(base_target[2])
        reach = geom.arm_forward + STOW_FORWARD_M
        return [base_target[0] + math.cos(yaw) * reach, base_target[1] + math.sin(yaw) * reach, height_z]

    carry_z = desk_top + max(task["target_heights"]) + HAND_TO_FINGERTIP_M + CLEARANCE_M
    try:
        fingers = FINGERS_OPEN
        arm_to(stow_point(carry_z), 90, "stow", -1)
        for i, path in enumerate(task["targets"]):
            height = task["target_heights"][i]
            record = records[i]
            positions, _ = can_poses()
            pre, pose, yaw, edge = desk_approach(positions[i][:2], desk_rect, geom)
            record["desk_edge"] = edge
            route_to(pre, pose, yaw, "drive_to_desk", i)
            # Lift and stow high enough to clear any clutter between the can and the stow point.
            can_xy = tuple(can_poses()[0][i][:2])
            can_carry_z = max(carry_z, clutter_safe_hand_z(task, height, (can_xy, stow_point(carry_z)[:2])))
            record["carry_hand_z_m"] = round(float(can_carry_z), 4)
            max_z = float(start_positions[i][2])
            for phase, budget in MOBILE_PHASES:
                positions, orientations = can_poses()
                can_pos = positions[i]
                grip_hand_z = can_pos[2] + height / 2 - GRIP_BELOW_TOP_M + HAND_TO_FINGERTIP_M
                if phase == "close":
                    record["tilt_at_grasp_deg"] = round(tilt_deg(orientations[i]), 1)
                    fingers = FINGERS_CLOSED
                    for _ in range(budget):
                        advance(phase, i, hold_arm())
                    continue
                target = {
                    "above": [can_pos[0], can_pos[1], grip_hand_z + CLEARANCE_M],
                    "descend": [can_pos[0], can_pos[1], grip_hand_z],
                    "lift": [can_pos[0], can_pos[1], can_carry_z],
                    "stow": stow_point(can_carry_z),
                }[phase]
                err = arm_to(target, budget, phase, i)
                if phase == "descend":
                    record["ik_error_at_grasp_m"] = round(err, 4)
                max_z = max(max_z, float(can_poses()[0][i][2]))
            record["max_lift_m"] = round(max_z - float(start_positions[i][2]), 4)
            drive([pre], yaw, "back_off", i)
            bpre, bpose, byaw = bin_approach(
                tuple(goal_center[:2]), bin_half, tuple(base_target[:2]), desk_rect, keep_out=[obstacles[0], *obstacles[2:]], geom=geom
            )
            route_to(bpre, bpose, byaw, "drive_to_bin", i)
            positions, _ = can_poses()
            hand_pos = hand.get_world_poses()[0].numpy()[0]
            record["held_at_bin"] = bool(np.linalg.norm(positions[i] - hand_pos) < 0.2)
            drop_xy = drop_point(i, goal_min, goal_max, drop_pattern)
            release_hand_z = goal_max[2] + RELEASE_ABOVE_RIM_M + height - GRIP_BELOW_TOP_M + HAND_TO_FINGERTIP_M
            for phase, budget in DROP_PHASES:
                if phase == "release":
                    record["z_at_release_m"] = round(float(can_poses()[0][i][2]), 4)
                    fingers = FINGERS_OPEN
                    for _ in range(budget):
                        advance(phase, i, hold_arm())
                    continue
                target = {
                    "over_bin": [*drop_xy, release_hand_z],
                    "retreat": [*drop_xy, release_hand_z + 0.12],
                    "stow": stow_point(carry_z),
                }[phase]
                arm_to(target, budget, phase, i)
            positions, _ = can_poses()
            landed[i] = over_bin(positions[i], height)
            record["landed_over_bin"] = landed[i]
            drive([bpre], byaw, "back_off", i)
        for _ in range(60):
            advance("settle", -1, hold_arm())
    except Exception as exc:  # noqa: BLE001 - a crash is a result worth recording, not a lost run
        error = repr(exc)
    wall_seconds = time.monotonic() - wall_start
    if video is not None:
        try:
            frames = video.close()
            run.add_artifact(video.path, description=f"Review camera, {frames} frames at sim speed")
            run.add_result("video_frames", frames)
        except Exception as exc:  # noqa: BLE001
            run.add_result("video_error", repr(exc))
    if review_rgb is not None:
        try:
            review_rgb.detach([review_product])
            review_product.destroy()
        except Exception:  # noqa: BLE001, S110 - cleanup only
            pass

    final_positions, final_orientations = can_poses()
    cleared = 0
    for i, record in enumerate(records):
        pos = final_positions[i]
        in_bin = bool(np.all(pos >= goal_min) and np.all(pos <= goal_max))
        perched = bool(np.all(pos[:2] >= goal_min[:2]) and np.all(pos[:2] <= goal_max[:2]) and pos[2] > goal_max[2])
        lifted = record.get("max_lift_m", 0.0) > 0.05
        on_desk = bool(
            desk_rect[0] <= pos[0] <= desk_rect[2] and desk_rect[1] <= pos[1] <= desk_rect[3] and pos[2] > desk_top - 0.02
        )
        if in_bin:
            reason = "none"
        elif i in displaced:
            reason = "displaced"
            record["displaced"] = displaced[i]
        elif perched:
            reason = "perched"
        elif lifted and record.get("held_at_bin") is False:
            reason = "dropped_in_transit"
        elif lifted and record.get("held_at_bin"):
            reason = "missed_bin"
        elif record.get("tilt_at_grasp_deg", 0.0) > 45:
            reason = "tipped"
        elif record.get("ik_error_at_grasp_m", 0.0) > 0.03:
            reason = "unreachable"
        elif on_desk:
            reason = "not_lifted"
        else:
            reason = "knocked_off"
        record.update(
            {
                "final_m": pos.round(4).tolist(),
                "final_tilt_deg": round(tilt_deg(final_orientations[i]), 1),
                "in_bin": in_bin,
                "lifted": lifted,
                "failure_reason": reason,
            }
        )
        cleared += in_bin
        detail = reason
        if i in displaced:
            d = displaced[i]
            detail = f"displaced at t={d['t']} s while handling can {d['while_can']} ({d['phase']})"
        run.check(f"can_{i} in bin", in_bin, detail=detail)
    run.check("controller ran without exceptions", error is None, detail=str(error))
    run.check("routes found around desk and bin", not route_failures, detail=json.dumps(route_failures))
    run.check(
        "base footprint stayed clear of the desk (bounding-box proxy)",
        min_desk_gap >= 0.0,
        detail=f"min gap {min_desk_gap:.3f} m",
    )
    if floor_obstacles:
        run.check(
            "base footprint stayed clear of floor obstacles (proxy)",
            min_obstacle_gap >= 0.0,
            detail=f"min gap {min_obstacle_gap:.3f} m",
        )
    run.check("no clutter contact (proxy)", not contacts, detail=json.dumps(contacts) if contacts else "none")
    run.check("all cans cleared", cleared == len(records), detail=f"{cleared}/{len(records)}")

    (output / "trajectory.json").write_text(json.dumps({"task": task, "samples": trajectory}))
    run.add_artifact(output / "trajectory.json", description="Base, hand and can positions at 10 Hz, by phase")
    run.add_results(
        {
            "robot": task["robot_type"],
            "scene_asset": scene_asset,
            "scene_version": scene_version,
            "seed": seed,
            "xy_jitter_m": xy_jitter_m,
            "drop_pattern": drop_pattern,
            "cans_total": len(records),
            "cans_cleared": cleared,
            "sim_seconds": round(step / 60, 2),
            "wall_seconds": round(wall_seconds, 2),
            "realtime_factor": round(step / 60 / wall_seconds, 3) if wall_seconds > 0 else None,
            "min_base_desk_gap_m": round(float(min_desk_gap), 4),
            "min_base_obstacle_gap_m": round(float(min_obstacle_gap), 4) if floor_obstacles else None,
            "clutter": [box["name"] for box in task["clutter"]],
            "clutter_contacts": contacts,
            "error": error,
            "cans": records,
        }
    )
    try:
        capture_images(run, output, eye, look_at)
    except Exception as exc:  # noqa: BLE001
        run.add_result("capture_error", repr(exc))


# ── Scene acceptance: is the world itself sound, before any robot is judged on it? ───────────────


@antioch.scenario(
    tags=["scene-check"],
    # Same timing as the robot scenarios (physics = render = 60 Hz): with 120 Hz physics the end-of-run
    # Replicator capture stalled for ~5 min on fresh sessions ("renderer failed to advance").
    config=antioch.SimulationConfig(physics_dt=1 / 60, render_dt=1 / 60),
)
def scene_check(
    run: antioch.ScenarioRun,
    scene_asset: str = "desk-eval/simple-desk",
    scene_version: str = "",
    settle_s: float = antioch.param(2.0, ge=0.5, le=10.0, description="Seconds to let everything settle"),
    save_images: bool = antioch.param(False, description="Save perspective/top stills (slow on a cold session)"),
) -> None:
    """Drop probes on the desk and let the scene settle with no robot: separates scene problems from robot failures."""
    import json
    import math
    from pathlib import Path

    import numpy as np
    from isaacsim.core.api.objects import DynamicCuboid
    from isaacsim.core.experimental.prims import RigidPrim
    from pxr import Usd, UsdLux, UsdPhysics

    world = antioch.world()
    stage = antioch.stage()
    antioch.load_asset(scene_asset, prim_path="/World/Scene", version=scene_version or None)
    world.scene.add_ground_plane()
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(1500)
    task = discover(stage, "/World/Scene")
    run.check("scene follows the task contract", bool(task["targets"]), detail=f"{len(task['targets'])} targets")
    if not task["targets"]:
        return
    desk_top = task["support_top_z"]
    (xmin, ymin), (xmax, ymax) = task["support_min_xy"], task["support_max_xy"]

    # Static parts must not be dynamic: clutter, obstacles and the desk.
    dynamic = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Scene")):
        role = prim.GetCustomDataByKey(ROLE_KEY)
        if role in (ROLE_SUPPORT, ROLE_CLUTTER, ROLE_OBSTACLE):
            dynamic += [str(p.GetPath()) for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    run.check("desk, clutter and obstacles are static", not dynamic, detail=json.dumps(dynamic) if dynamic else "ok")

    cans = RigidPrim(paths=task["targets"])
    positions0 = cans.get_world_poses()[0].numpy()
    inside = [
        f"{task['targets'][j]}~{box['name']}"
        for j, pos in enumerate(positions0)
        for box in task["clutter"]
        if inside_box(pos, box, 0.0265, task["target_heights"][j] / 2 - 0.005)
    ]
    run.check("no target starts inside clutter", not inside, detail=json.dumps(inside) if inside else "ok")

    # Probe cubes on a 3 x 3 grid over the desk, skipping spots taken by clutter, targets or the bin.
    goal_min, goal_max = task["goal_min"], task["goal_max"]
    probes, skipped = [], 0
    for fx in (-0.6, 0.0, 0.6):
        for fy in (-0.6, 0.0, 0.6):
            x = (xmin + xmax) / 2 + fx * (xmax - xmin) / 2
            y = (ymin + ymax) / 2 + fy * (ymax - ymin) / 2
            blocked = any(inside_box((x, y, desk_top + 0.01), box, 0.05, 0.05) for box in task["clutter"])
            blocked |= any(math.dist((x, y), p[:2]) < 0.08 for p in positions0)
            blocked |= goal_min[0] - 0.05 <= x <= goal_max[0] + 0.05 and goal_min[1] - 0.05 <= y <= goal_max[1] + 0.05
            if blocked:
                skipped += 1
                continue
            probes.append(
                world.scene.add(
                    DynamicCuboid(
                        prim_path=f"/World/Probe_{len(probes)}",
                        name=f"probe_{len(probes)}",
                        position=np.array([x, y, desk_top + 0.15]),
                        size=0.04,
                        mass=0.04,
                        color=np.array([0.9, 0.5, 0.1]),
                    )
                )
            )
    world.reset()
    # Render while settling, as the robot scenarios do: on a fresh session a renderer that has never produced
    # a frame makes the final Replicator capture stall for minutes ("renderer failed to advance").
    for _ in range(int(settle_s * 60)):
        run.raise_if_cancelled()
        world.step(render=True)

    probe_z = [float(p.get_world_pose()[0][2]) for p in probes]
    probe_err = [abs(z - (desk_top + 0.02)) for z in probe_z]
    run.check(
        "desk supports objects",
        bool(probes) and max(probe_err) < 0.005,
        detail=f"{len(probes)} probes, worst {max(probe_err) * 1000:.1f} mm off the desk top ({skipped} spots skipped)" if probes else "no free spot for probes",
    )
    positions1, orientations1 = (a.numpy() for a in cans.get_world_poses())
    moved = np.linalg.norm(positions1 - positions0, axis=1)
    tilts = [tilt_deg(q) for q in orientations1]
    run.check(
        "targets are stable",
        bool(np.all(moved < 0.01)) and max(tilts) < 5.0,
        detail=f"max move {moved.max() * 1000:.1f} mm, max tilt {max(tilts):.1f} deg",
    )
    on_desk = [
        bool(xmin <= p[0] <= xmax and ymin <= p[1] <= ymax and abs(p[2] - (desk_top + h / 2)) < 0.01)
        for p, h in zip(positions1, task["target_heights"], strict=True)
    ]
    run.check("targets rest on the desk top", all(on_desk), detail=str(on_desk))

    robot_type = task["robot_type"]
    if robot_type in GEOMETRY:
        geom = GEOMETRY[robot_type]
        start = task["mount"][:2]
        gaps = {"desk": footprint_gap(start, task["mount_yaw"], (xmin, ymin, xmax, ymax), geom)}
        gaps["bin"] = footprint_gap(start, task["mount_yaw"], (goal_min[0], goal_min[1], goal_max[0], goal_max[1]), geom)
        for box in task["obstacles"]:
            gaps[box["name"]] = footprint_gap(start, task["mount_yaw"], (box["min"][0], box["min"][1], box["max"][0], box["max"][1]), geom)
        run.check("robot start is free", min(gaps.values()) >= 0.0, detail=json.dumps({k: round(v, 3) for k, v in gaps.items()}))

    run.add_results(
        {
            "scene_asset": scene_asset,
            "scene_version": scene_version,
            "desk_top_z": desk_top,
            "desk_xy": [xmin, ymin, xmax, ymax],
            "probe_z": probe_z,
            "target_moves_m": [round(float(m), 4) for m in moved],
            "target_tilts_deg": [round(t, 2) for t in tilts],
            "clutter": [box["name"] for box in task["clutter"]],
            "obstacles": [box["name"] for box in task["obstacles"]],
        }
    )
    if not save_images:
        return
    output = Path("outputs/scene-check")
    output.mkdir(parents=True, exist_ok=True)
    points = [(xmin, ymin), (xmax, ymax), (goal_min[0], goal_min[1]), tuple(task["mount"][:2])]
    eye, look_at = review_view(points, desk_top)
    try:
        capture_images(run, output, eye, look_at)
    except Exception as exc:  # noqa: BLE001
        run.add_result("capture_error", repr(exc))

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
    ("release", 30),
    ("retreat", 40),
)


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
    from pxr import Usd, UsdGeom

    found = {ROLE_SUPPORT: [], ROLE_TARGET: [], ROLE_GOAL: [], ROLE_ROBOT_BASE: []}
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
    mount = xforms.GetLocalToWorldTransform(found[ROLE_ROBOT_BASE][0]).ExtractTranslation()
    targets = sorted(found[ROLE_TARGET], key=lambda p: p.GetCustomDataByKey("task:index") or 0)
    heights = [bounds.ComputeWorldBound(p).ComputeAlignedRange().GetSize()[2] for p in targets]
    return {
        "support_top_z": float(support_top),
        "goal_min": [float(v) for v in goal_min],
        "goal_max": [float(v) for v in goal_max],
        "mount": [float(v) for v in mount],
        "targets": [str(p.GetPath()) for p in targets],
        "target_heights": [float(h) for h in heights],
    }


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


def review_view(points, desk_top: float) -> tuple[list[float], list[float]]:
    """Eye and look-at point framing the robot, the cans and the bin, with headroom for the raised arm."""
    xy = [sum(float(p[0]) for p in points) / len(points), sum(float(p[1]) for p in points) / len(points)]
    target = [xy[0], xy[1], desk_top + 0.3]
    return [t + o for t, o in zip(target, REVIEW_OFFSET, strict=True)], target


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


def set_review_blueprint(run: antioch.ScenarioRun, can_count: int) -> None:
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
                        target = [record["grasp_xy"][0], record["grasp_xy"][1], desk_top + height + HAND_TO_FINGERTIP_M + CLEARANCE_M]
                    elif phase in ("carry", "release"):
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

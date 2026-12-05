"""Franka clears cans off a desk into a bin, in a scene published by the pipeline.

The scene is any USD asset that follows the task contract: prims tagged with ``task:role`` for the
desk (``support``), the cans (``target``), the bin (``goal``, with ``task:goal_min``/``task:goal_max``
bounds) and the robot mount (``robot_base``). Generated and scanned desks are evaluated the same way.
"""

import antioch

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
RELEASE_BOTTOM_ABOVE_GOAL_M = 0.10  # can bottom height over the bin floor when released (clears walls)
SAMPLE_EVERY = 6  # log at 10 Hz with 60 Hz physics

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


def capture_images(run: antioch.ScenarioRun, output, target) -> None:
    """Save a perspective and a top-down PNG of the final state; never fails the task."""
    import numpy as np
    import omni.replicator.core as rep
    from PIL import Image
    from pxr import Gf, UsdGeom

    world = antioch.world()
    stage = antioch.stage()
    world.pause()
    rep.orchestrator.set_capture_on_play(False)
    camera = UsdGeom.Camera.Define(stage, "/World/ReviewCamera")
    camera.CreateFocalLengthAttr(24)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100))
    camera_op = UsdGeom.Xformable(camera).AddTransformOp()
    product = rep.create.render_product(str(camera.GetPath()), (960, 720))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
    rgb.attach([product])
    tx, ty, tz = target
    views = {
        "perspective": ([tx + 1.3, ty - 1.3, tz + 0.9], Gf.Vec3d(0, 0, 1)),
        "top": ([tx, ty, tz + 1.8], Gf.Vec3d(0, 1, 0)),
    }
    try:
        for name, (eye, up) in views.items():
            camera_op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(tx, ty, tz), up).GetInverse())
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
) -> None:
    """Pick every can off the desk and drop it in the bin; record why each can was or wasn't cleared."""
    import json
    from pathlib import Path

    import numpy as np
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

    def can_poses():
        positions, orientations = cans.get_world_poses()
        return positions.numpy(), orientations.numpy()

    start_positions, _ = can_poses()
    records = []
    trajectory = []
    step = 0
    error = None

    def advance(phase: str, index: int) -> None:
        nonlocal step
        world.step(render=False)
        step += 1
        if step % SAMPLE_EVERY == 0:
            positions, _ = can_poses()
            _, hand, _ = robot.get_current_state()
            trajectory.append(
                {
                    "t": round(step / 60, 3),
                    "can": index,
                    "phase": phase,
                    "hand": np.asarray(hand).reshape(-1)[:3].round(4).tolist(),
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
                    release_hand_z = goal_min[2] + RELEASE_BOTTOM_ABOVE_GOAL_M + height - GRIP_BELOW_TOP_M + HAND_TO_FINGERTIP_M
                    if phase == "above":
                        target = [can_pos[0], can_pos[1], grip_hand_z + CLEARANCE_M]
                    elif phase == "descend":
                        target = [can_pos[0], can_pos[1], grip_hand_z]
                    elif phase == "lift":
                        target = [record["grasp_xy"][0], record["grasp_xy"][1], desk_top + height + HAND_TO_FINGERTIP_M + CLEARANCE_M]
                    elif phase in ("carry", "release"):
                        target = [goal_center[0], goal_center[1], release_hand_z]
                    elif phase == "retreat":
                        target = [goal_center[0], goal_center[1], release_hand_z + 0.1]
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
            records.append(record)
        for _ in range(60):
            advance("settle", -1)
    except Exception as exc:  # noqa: BLE001 - a crash is a result worth recording, not a lost run
        error = repr(exc)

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
        if in_bin:
            reason = "none"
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
        run.check(f"can_{i} in bin", in_bin, detail=reason)
    run.check("controller ran without exceptions", error is None, detail=str(error))
    run.check("all cans cleared", cleared == len(task["targets"]), detail=f"{cleared}/{len(task['targets'])}")

    output = Path("outputs/clear-desk")
    output.mkdir(parents=True, exist_ok=True)
    (output / "trajectory.json").write_text(json.dumps({"task": task, "samples": trajectory}))
    run.add_artifact(output / "trajectory.json", description="Hand and can positions at 10 Hz, by phase")
    run.add_results(
        {
            "scene_asset": scene_asset,
            "scene_version": scene_version,
            "seed": seed,
            "xy_jitter_m": xy_jitter_m,
            "cans_total": len(task["targets"]),
            "cans_cleared": cleared,
            "sim_seconds": round(step / 60, 2),
            "error": error,
            "cans": records,
        }
    )
    try:
        capture_images(run, output, (float(goal_center[0]) + 0.3, float(goal_center[1]) - 0.2, desk_top))
    except Exception as exc:  # noqa: BLE001 - evidence capture must not change the verdict
        run.add_result("capture_error", repr(exc))

"""Nines Hunter, Isaac side: replay planned SO-101 bar pick-and-place trials in Antioch and check them.

The plans (joint waypoints) are made locally by nines_port.py with the MuJoCo practice code, so
MuJoCo and Isaac run *exactly* the same worlds and the same actions. Two scenarios:

  so101_kin_check  move the arm through test poses and record link positions, so nines_port.py can
                   confirm the MuJoCo and Isaac SO-101 models agree (joint signs, zeros, base frame)
  bar_batch        run a whole batch of trials in one session and write trials.jsonl
"""

import antioch

DT = 1 / 120
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def _setup(robot_asset: str, robot_version: str, extra=None):
    """Ground, light, SO-101 (and anything `extra` adds before the reset). Returns world, stage, robot info."""
    import numpy as np
    from isaacsim.core.experimental.prims import Articulation
    from pxr import Usd, UsdLux, UsdPhysics

    from so101.recording import dof_indices

    world = antioch.world()
    stage = antioch.stage()
    world.scene.add_ground_plane()
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(1500)
    antioch.load_asset(robot_asset, prim_path="/World/so101", version=robot_version)
    made = extra(world) if extra else None
    world.reset()
    roots = [
        str(p.GetPath())
        for p in Usd.PrimRange(stage.GetPrimAtPath("/World/so101"))
        if p.HasAPI(UsdPhysics.ArticulationRootAPI)
    ]
    if len(roots) != 1:
        raise ValueError(f"expected one articulation root, found {roots}")
    robot = Articulation(roots[0])
    indices = dof_indices(list(robot.dof_names))
    lower, upper = (np.asarray(a.numpy()[0, indices], dtype=float) for a in robot.get_dof_limits())
    return world, stage, robot, indices, lower, upper, made


def _to_isaac(q_mj, grip_range_mj, lower, upper):
    """MuJoCo radians -> Isaac targets. Arm joints: same radians. Gripper: map range onto range.
    Returns (targets, number of joints that had to be clipped)."""
    import numpy as np

    q = np.asarray(q_mj, dtype=float).copy()
    lo, hi = grip_range_mj
    q[5] = lower[5] + (q[5] - lo) / (hi - lo) * (upper[5] - lower[5])
    clipped = int(np.sum((q < lower - 1e-6) | (q > upper + 1e-6)))
    return np.clip(q, lower, upper), clipped


@antioch.scenario(
    tags=["nines", "so101", "validation"],
    capture=False,
    config=antioch.SimulationConfig(physics_dt=DT, render_dt=DT),
)
def so101_kin_check(
    run: antioch.ScenarioRun,
    configs: str = antioch.param("sim/batches/kin.json", description="Joint configs made by nines_port.py"),
    robot_asset: str = "robots/so101-follower",
    robot_version: str = "v2",
    settle_steps: int = antioch.param(90, ge=10, le=1200, description="Physics steps to hold each pose"),
) -> None:
    """Record link world positions at known joint angles, for comparison with MuJoCo's SO-101."""
    import json
    from pathlib import Path

    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics

    spec = json.loads(Path(configs).read_text())
    world, stage, robot, indices, lower, upper, _ = _setup(robot_asset, robot_version)
    links = [
        p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/so101")) if p.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    paths = [str(p.GetPath()) for p in links]
    names = [p.GetName() for p in links]

    collisions = []
    for p in Usd.PrimRange(stage.GetPrimAtPath("/World/so101")):
        if p.HasAPI(UsdPhysics.CollisionAPI):
            approx = None
            if p.HasAPI(UsdPhysics.MeshCollisionAPI):
                approx = UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get()
            collisions.append({"path": str(p.GetPath()), "type": p.GetTypeName(), "approximation": approx})

    readers = {}
    try:
        from isaacsim.core.experimental.prims import RigidPrim

        view = RigidPrim(paths)
        readers["rigidprim"] = lambda: np.asarray(view.get_world_poses()[0].numpy(), dtype=float)
    except Exception as exc:  # record, don't crash: we only need one reader to work
        reader_errors = {"rigidprim": str(exc)[:300]}
    else:
        reader_errors = {}

    def usd_positions():
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        return np.asarray(
            [list(cache.GetLocalToWorldTransform(p).ExtractTranslation()) for p in links], dtype=float
        )

    readers["usd"] = usd_positions

    samples = []
    for config in spec["configs"]:
        run.raise_if_cancelled()
        target, clipped = _to_isaac(config, spec["gripper_range_mujoco"], lower, upper)
        robot.set_dof_positions([target.tolist()], dof_indices=indices)
        robot.set_dof_velocities(np.zeros((1, 6)), dof_indices=indices)
        robot.set_dof_position_targets([target.tolist()], dof_indices=indices)
        for _ in range(settle_steps):
            world.step(render=False)
        measured = np.asarray(robot.get_dof_positions().numpy()[0, indices], dtype=float)
        poses = {}
        for name, read in readers.items():
            try:
                poses[name] = read().round(5).tolist()
            except Exception as exc:
                poses[name] = f"error: {exc}"[:300]
        samples.append(
            {"config_mujoco": config, "target": target.round(5).tolist(), "clipped": clipped,
             "measured": measured.round(5).tolist(), "poses": poses}
        )

    out = Path("outputs/nines")
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "format": "nines-kin-v1", "dof_names": list(robot.dof_names), "joint_order": JOINTS,
        "lower": lower.round(5).tolist(), "upper": upper.round(5).tolist(),
        "link_names": names, "link_paths": paths, "collisions": collisions, "samples": samples,
        "reader_errors": reader_errors,
    }
    (out / "kin_check.json").write_text(json.dumps(report, indent=1))
    run.add_artifact(out / "kin_check.json", description="Link positions at known joint angles")

    def moved(name):
        vals = [s["poses"].get(name) for s in samples]
        if any(not isinstance(v, list) for v in vals):
            return False
        arr = np.asarray(vals)
        return bool(np.ptp(arr, axis=0).max() > 0.02)

    working = [n for n in readers if moved(n)]
    tracking = max(float(np.abs(np.asarray(s["measured"][:5]) - np.asarray(s["target"][:5])).max())
                   for s in samples)
    run.add_results({"links": len(paths), "rigidprim_reader_ok": "rigidprim" in working,
                     "usd_reader_ok": "usd" in working, "worst_arm_tracking_error_rad": tracking,
                     "gripper_lower_rad": float(lower[5]), "gripper_upper_rad": float(upper[5])})
    run.check("six named joints", len(indices) == 6)
    run.check("a link-pose reader sees the arm move", bool(working))
    run.check("arm reaches commanded poses (< 0.05 rad)", tracking < 0.05)


@antioch.scenario(
    tags=["nines", "so101"],
    capture=False,
    config=antioch.SimulationConfig(physics_dt=DT, render_dt=DT, viewport_updates=True),
)
def bar_batch(
    run: antioch.ScenarioRun,
    batch: str = antioch.param("sim/batches/batch.json", description="Batch made by nines_port.py"),
    robot_asset: str = "robots/so101-follower",
    robot_version: str = "v2",
    settle_s: float = antioch.param(0.15, ge=0, le=2, description="Extra hold after each waypoint"),
    frames: int = antioch.param(0, ge=0, le=20, description="Save review images for this many trials"),
    trace_hz: int = antioch.param(30, ge=0, le=120, description="Trajectory samples per second (0 = none)"),
) -> None:
    """Run every trial of a batch: reset the arm and bar, follow the planned waypoints, check the outcome."""
    import json
    import math
    import time
    from pathlib import Path

    import numpy as np
    from isaacsim.core.api.objects import DynamicCuboid

    spec = json.loads(Path(batch).read_text())
    trials = spec["trials"]
    L, t = trials[0]["world"]["length_m"], trials[0]["world"]["thick_m"]
    if any(abs(tr["world"]["length_m"] - L) > 1e-9 or abs(tr["world"]["thick_m"] - t) > 1e-9 for tr in trials):
        raise ValueError("bar_batch needs one bar size per batch; make the batch with --length/--thick")
    R = np.asarray(spec.get("frame", {}).get("R", np.eye(3)), dtype=float)   # MuJoCo world -> Isaac world
    T = np.asarray(spec.get("frame", {}).get("t", [0, 0, 0]), dtype=float)
    frame_yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    goal = spec["goal"]

    holder = {}

    def add_bar(world):
        material = None
        try:
            from isaacsim.core.api.materials import PhysicsMaterial

            material = PhysicsMaterial(prim_path="/World/Materials/bar", static_friction=1.0,
                                       dynamic_friction=1.0, restitution=0.0)
        except Exception as exc:
            holder["material_error"] = str(exc)[:300]
        kwargs = dict(prim_path="/World/bar", name="bar", position=np.array([0.21, 0.02, t / 2]),
                      size=1.0, scale=np.array([L, t, t]), mass=0.03, color=np.array([0.9, 0.3, 0.2]))
        if material is not None:
            kwargs["physics_material"] = material
        holder["bar"] = world.scene.add(DynamicCuboid(**kwargs))
        holder["material"] = material

    world, stage, robot, indices, lower, upper, _ = _setup(robot_asset, robot_version, add_bar)
    bar, material = holder["bar"], holder["material"]
    if frames:
        from isaacsim.core.utils.viewports import set_camera_view

        set_camera_view(eye=[0.55, -0.45, 0.4], target=[0.17, 0.08, 0.03])
        antioch.capture_viewport()

    def bar_state():
        pos, quat = bar.get_world_pose()
        pos = R.T @ (np.asarray(pos, dtype=float) - T)          # back into the MuJoCo frame
        w, x, y, z = (float(v) for v in quat)
        axis = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])  # bar long axis
        yaw = math.degrees(math.atan2(axis[1], axis[0])) - frame_yaw
        tilt = math.degrees(math.asin(min(1.0, abs(axis[2]))))
        return pos, (yaw + 90) % 180 - 90, tilt

    out = Path("outputs/nines")
    out.mkdir(parents=True, exist_ok=True)
    rows, issues, started = [], {"clipped": 0, "mass": 0, "friction": 0}, time.monotonic()
    every = max(1, round(1 / (trace_hz * DT))) if trace_hz else 0
    g_lo, g_hi = spec["gripper_range_mujoco"]

    def to_mj(q):  # Isaac joint state -> MuJoCo convention, so traces compare directly with MuJoCo
        q = [float(v) for v in q]
        q[5] = g_lo + (q[5] - lower[5]) / (upper[5] - lower[5]) * (g_hi - g_lo)
        return [round(v, 5) for v in q]

    traces = (out / "traces.jsonl").open("w") if every else None
    with (out / "trials.jsonl").open("w") as file:
        for k, trial in enumerate(trials):
            run.raise_if_cancelled()
            wd = trial["world"]
            # --- reset the world for this trial
            try:
                bar.set_mass(float(wd["mass_kg"]))
            except Exception:
                issues["mass"] += 1
            try:
                material.set_static_friction(float(wd["friction"]))
                material.set_dynamic_friction(float(wd["friction"]))
            except Exception:
                issues["friction"] += 1
            yaw = math.radians(wd["bar_yaw_deg"] + frame_yaw)
            bar.set_world_pose(
                position=R @ np.array([wd["bar_x"], wd["bar_y"], t / 2]) + T,
                orientation=np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]),
            )
            bar.set_linear_velocity(np.zeros(3))
            bar.set_angular_velocity(np.zeros(3))
            start, clipped = _to_isaac(trial["start_q"], spec["gripper_range_mujoco"], lower, upper)
            issues["clipped"] += clipped
            robot.set_dof_positions([start.tolist()], dof_indices=indices)
            robot.set_dof_velocities(np.zeros((1, 6)), dof_indices=indices)
            robot.set_dof_position_targets([start.tolist()], dof_indices=indices)
            render = k < frames
            for _ in range(int(0.2 / DT)):
                world.step(render=render)
            # --- follow the plan
            prev, max_z, shots, tick = np.asarray(trial["start_q"], dtype=float), 0.0, [], 0
            for n_wp, wp in enumerate(trial["waypoints"]):
                goal_q = np.asarray([*wp["q"], wp["grip"]], dtype=float)
                n = max(1, round(wp["seconds"] / DT))
                for i in range(n + round(settle_s / DT)):
                    s = min((i + 1) / n, 1.0)
                    s = 3 * s * s - 2 * s ** 3
                    target, clipped = _to_isaac(prev + (goal_q - prev) * s, spec["gripper_range_mujoco"],
                                                lower, upper)
                    issues["clipped"] += clipped
                    robot.set_dof_position_targets([target.tolist()], dof_indices=indices)
                    world.step(render=render)
                    bpos, byaw, btilt = bar_state()
                    max_z = max(max_z, float(bpos[2]))
                    if traces is not None and tick % every == 0:
                        traces.write(json.dumps({
                            "id": trial["id"], "t": round(tick * DT, 4), "wp": n_wp,
                            "q": to_mj(robot.get_dof_positions().numpy()[0, indices]),
                            "target": [round(float(v), 5) for v in prev + (goal_q - prev) * s],
                            "bar": [round(float(v), 5) for v in bpos], "bar_yaw_deg": round(byaw, 2),
                            "bar_tilt_deg": round(btilt, 2)}) + "\n")
                    tick += 1
                prev = goal_q
                if render and n_wp in (3, 4, len(trial["waypoints"]) - 1):  # closed, lifted, finished
                    img = antioch.capture_viewport()
                    if img is not None and np.asarray(img).ndim == 3:
                        shots.append(np.asarray(img)[..., :3])
            # --- check the outcome (same checks as the MuJoCo practice code)
            pos, yaw_deg, tilt = bar_state()
            place_err = float(np.linalg.norm(pos[:2] - np.asarray(goal["xy"])))
            angle_err = abs((yaw_deg - goal["yaw_deg"] + 90) % 180 - 90)
            on_table = pos[2] < t / 2 + 0.005 and tilt < 10
            checks = {
                "lifted": max_z > spec["lift_check_z"],
                "placed": bool(on_table and place_err < goal["tol_m"]),
                "aligned": bool(on_table and angle_err < goal["tol_deg"]),
            }
            row = {"id": trial["id"], "seed": trial.get("seed"), "passed": all(checks.values()), "checks": checks,
                   "max_bar_z": round(max_z, 4), "place_error_mm": round(place_err * 1000, 1),
                   "place_angle_error_deg": round(angle_err, 1), "final_tilt_deg": round(tilt, 1),
                   "final_bar": [round(float(v), 4) for v in pos]}
            file.write(json.dumps(row) + "\n")
            file.flush()
            rows.append(row)
            if shots:
                from PIL import Image

                strip = np.concatenate(shots, axis=1).astype("uint8")
                path = out / f"trial_{trial['id']:04d}.png"
                Image.fromarray(strip).save(path)
                run.add_artifact(path, description=f"trial {trial['id']}: closed | lifted | finished")
    run.add_artifact(out / "trials.jsonl", description="One row per trial: checks and errors")
    if traces is not None:
        traces.close()
        run.add_artifact(out / "traces.jsonl", description="Trajectories: joints, targets, bar pose")
    n = len(rows)
    passed = sum(r["passed"] for r in rows)
    run.add_results({
        "trials": n, "passed": passed, "success_rate": passed / max(n, 1),
        "failed_lifted": sum(not r["checks"]["lifted"] for r in rows),
        "failed_placed": sum(not r["checks"]["placed"] for r in rows),
        "failed_aligned": sum(not r["checks"]["aligned"] for r in rows),
        "seconds_per_trial": (time.monotonic() - started) / max(n, 1),
        "clipped_targets": issues["clipped"], "mass_not_set": issues["mass"],
        "friction_not_set": issues["friction"],
    })
    if holder.get("material_error"):
        (out / "material_error.txt").write_text(holder["material_error"])
        run.add_artifact(out / "material_error.txt")
    run.check("every trial ran", n == len(trials))
    run.check("bar mass and friction were applied", issues["mass"] == 0 and issues["friction"] == 0)

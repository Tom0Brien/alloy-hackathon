"""Nines Hunter, Isaac side (task-generic): build any scene of boxes, cylinders and spheres, replay planned
SO-101 trials and record what every object did. The checks are evaluated locally by nines_core.evaluate,
with exactly the same code as the MuJoCo runs, so the two simulators are judged identically.

Batch file (written by handover.py):
  {"format": "nines-task-batch-v1", "gripper_range_mujoco": [lo, hi], "frame": {"R":..,"t":..} (optional),
   "objects": [scene objects: name, shape, size | radius/height, xy, yaw_deg, movable, mass_kg, friction],
   "trials": [{"id": 0, "world": {"objects": {name: {x, y, yaw_deg, mass_kg, friction}}},
               "start_q": [6], "waypoints": [{"q": [5], "grip": g, "seconds": s}, ...]}]}
"""

import antioch

DT = 1 / 120
RENDER_EVERY = 4  # when watching, draw every 4th physics step (30 fps): same look, much faster
IMAGE_EVERY = 12  # when rendering, send a camera frame to Telemetry every 12 physics steps (10 fps)
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


@antioch.scenario(
    tags=["nines", "so101"],
    capture=False,
    config=antioch.SimulationConfig(physics_dt=DT, render_dt=DT, viewport_updates=True),
)
def task_batch(
    run: antioch.ScenarioRun,
    batch: str = antioch.param("sim/batches/task.json", description="Batch made by handover.py"),
    robot_asset: str = "robots/so101-follower",
    robot_version: str = "v2",
    settle_s: float = antioch.param(0.15, ge=0, le=2, description="Extra hold after each waypoint"),
    frames: int = antioch.param(0, ge=0, le=20, description="Save review images for this many trials"),
    trace_hz: int = antioch.param(30, ge=0, le=120, description="Trajectory samples per second (0 = none)"),
) -> None:
    """Run every trial: reset the arm and objects, follow the planned waypoints, record object poses."""
    import json
    import math
    import time
    from pathlib import Path

    import numpy as np
    from isaacsim.core.experimental.prims import Articulation
    from pxr import Usd, UsdLux, UsdPhysics

    from so101.recording import dof_indices

    spec = json.loads(Path(batch).read_text())
    R = np.asarray(spec.get("frame", {}).get("R", np.eye(3)), dtype=float)  # robot frame -> Isaac world
    T = np.asarray(spec.get("frame", {}).get("t", [0, 0, 0]), dtype=float)
    frame_yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    objs = spec["objects"]

    def rest_z(o):
        return {"box": lambda: o["size"][2] / 2, "cylinder": lambda: o["height"] / 2,
                "sphere": lambda: o["radius"]}[o["shape"]]()

    def quat(yaw_deg):
        a = math.radians(yaw_deg + frame_yaw)
        return np.array([math.cos(a / 2), 0, 0, math.sin(a / 2)])

    world = antioch.world()
    stage = antioch.stage()
    world.scene.add_ground_plane()
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(1500)
    antioch.load_asset(robot_asset, prim_path="/World/so101", version=robot_version)

    from isaacsim.core.api import objects as iso

    prims, materials, problems = {}, {}, []
    for k, o in enumerate(objs):
        name, movable = o["name"], o.get("movable", True)
        path = f"/World/objects/{name}"
        try:
            from isaacsim.core.api.materials import PhysicsMaterial

            materials[name] = PhysicsMaterial(prim_path=f"/World/materials/{name}", static_friction=o.get("friction", 0.8),
                                              dynamic_friction=o.get("friction", 0.8), restitution=0.0)
        except Exception as exc:
            materials[name] = None
            problems.append(f"material {name}: {exc}")
        kw = dict(prim_path=path, name=name, position=R @ np.array([*o["xy"], rest_z(o)]) + T,
                  orientation=quat(o.get("yaw_deg", 0.0)),
                  color=np.array([0.9, 0.3, 0.2]) if movable else np.array([0.6, 0.6, 0.6]))
        if materials[name] is not None:
            kw["physics_material"] = materials[name]
        if movable:
            kw["mass"] = o.get("mass_kg", 0.05)
        if o["shape"] == "box":
            cls = iso.DynamicCuboid if movable else iso.FixedCuboid
            prim = cls(size=1.0, scale=np.array(o["size"]), **kw)
        elif o["shape"] == "cylinder":
            cls = iso.DynamicCylinder if movable else iso.FixedCylinder
            prim = cls(radius=o["radius"], height=o["height"], **kw)
        elif o["shape"] == "sphere":
            cls = iso.DynamicSphere if movable else iso.FixedSphere
            prim = cls(radius=o["radius"], **kw)
        else:
            raise ValueError(f"unknown shape {o['shape']}")
        prims[name] = world.scene.add(prim)

    world.reset()
    roots = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath("/World/so101"))
             if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots) != 1:
        raise ValueError(f"expected one articulation root, found {roots}")
    robot = Articulation(roots[0])
    indices = dof_indices(list(robot.dof_names))
    lower, upper = (np.asarray(a.numpy()[0, indices], dtype=float) for a in robot.get_dof_limits())
    g_lo, g_hi = spec["gripper_range_mujoco"]

    def to_isaac(q):
        q = np.asarray(q, dtype=float).copy()
        q[5] = lower[5] + (q[5] - g_lo) / (g_hi - g_lo) * (upper[5] - lower[5])
        return np.clip(q, lower, upper), int(np.sum((q < lower - 1e-6) | (q > upper + 1e-6)))

    def to_mj(q):
        q = [float(v) for v in q]
        q[5] = g_lo + (q[5] - lower[5]) / (upper[5] - lower[5]) * (g_hi - g_lo)
        return [round(v, 5) for v in q]

    def pose5(name):
        """[x, y, z, yaw_deg, tilt_deg] in the robot frame, like nines_core.pose5."""
        pos, qt = prims[name].get_world_pose()
        p = R.T @ (np.asarray(pos, dtype=float) - T)
        w, x, y, z = (float(v) for v in qt)
        r00, r10 = 1 - 2 * (y * y + z * z), 2 * (x * y + w * z)
        r22 = 1 - 2 * (x * x + y * y)
        return [float(p[0]), float(p[1]), float(p[2]), math.degrees(math.atan2(r10, r00)) - frame_yaw,
                math.degrees(math.acos(max(-1.0, min(1.0, r22))))]

    # --- Telemetry (console -> Scenarios -> run -> Telemetry). Never allowed to break the run.
    tel = {"on": True, "error": ""}
    logger = antioch.Logger("nines")
    try:
        import rerun as rr
    except Exception:
        rr = None

    def log(fn):
        if tel["on"]:
            try:
                fn()
            except Exception as exc:
                tel["on"], tel["error"] = False, f"{type(exc).__name__}: {exc}"[:300]

    sizes = {o["name"]: (max(o["size"][:2]) / 2 if o["shape"] == "box" else o["radius"]) for o in objs}

    if frames:
        from isaacsim.core.utils.viewports import set_camera_view

        set_camera_view(eye=[0.55, -0.45, 0.4], target=[0.17, 0.05, 0.03])
        antioch.capture_viewport()

    out = Path("outputs/nines")
    out.mkdir(parents=True, exist_ok=True)
    every = max(1, round(1 / (trace_hz * DT))) if trace_hz else 0
    names = [o["name"] for o in objs]
    movable = [o["name"] for o in objs if o.get("movable", True)]
    issues = {"clipped": 0, "mass": 0, "friction": 0}
    started, n_rows = time.monotonic(), 0
    traces = (out / "traces.jsonl").open("w") if every else None
    with (out / "trials.jsonl").open("w") as file:
        for k, trial in enumerate(spec["trials"]):
            run.raise_if_cancelled()
            for o in objs:  # --- reset every object for this world
                n, wo = o["name"], trial["world"]["objects"][o["name"]]
                if materials[n] is not None:
                    try:
                        materials[n].set_static_friction(float(wo["friction"]))
                        materials[n].set_dynamic_friction(float(wo["friction"]))
                    except Exception:
                        issues["friction"] += 1
                if n in movable:
                    try:
                        prims[n].set_mass(float(wo["mass_kg"]))
                    except Exception:
                        issues["mass"] += 1
                    prims[n].set_world_pose(position=R @ np.array([wo["x"], wo["y"], rest_z(o)]) + T,
                                            orientation=quat(wo["yaw_deg"]))
                    prims[n].set_linear_velocity(np.zeros(3))
                    prims[n].set_angular_velocity(np.zeros(3))
            start, c = to_isaac(trial["start_q"])
            issues["clipped"] += c
            robot.set_dof_positions([start.tolist()], dof_indices=indices)
            robot.set_dof_velocities(np.zeros((1, 6)), dof_indices=indices)
            robot.set_dof_position_targets([start.tolist()], dof_indices=indices)
            render = k < frames
            log(lambda trial=trial: logger.info(f"trial {trial['id']} start", path="events"))
            for _ in range(int(0.2 / DT)):
                world.step(render=render)
            meas = {n: {"init": pose5(n), "max_z": 0.0} for n in names}
            prev, tick, shots = np.asarray(trial["start_q"], dtype=float), 0, []
            for i, wp in enumerate(trial["waypoints"]):  # --- follow the plan
                goal = np.asarray([*wp["q"], wp["grip"]], dtype=float)
                n_steps = max(1, round(wp["seconds"] / DT))
                last_j = n_steps + round(settle_s / DT) - 1
                for j in range(last_j + 1):
                    s = min((j + 1) / n_steps, 1.0)
                    s = 3 * s * s - 2 * s ** 3
                    target, c = to_isaac(prev + (goal - prev) * s)
                    issues["clipped"] += c
                    robot.set_dof_position_targets([target.tolist()], dof_indices=indices)
                    world.step(render=render and (tick % RENDER_EVERY == 0 or j == last_j))  # ~30 fps
                    poses = {n: pose5(n) for n in movable}
                    for n in movable:
                        meas[n]["max_z"] = max(meas[n]["max_z"], poses[n][2])
                    if every and tick % every == 0:
                        q_now = to_mj(robot.get_dof_positions().numpy()[0, indices])

                        def send(q_now=q_now, poses=poses, trial=trial, i=i):
                            logger.scalar("trial", float(trial["id"]))
                            logger.scalar("phase", float(i))
                            for jn, qv in zip(JOINTS, q_now):
                                logger.scalar(f"joints/{jn}", qv)
                            for n in movable:
                                logger.scalar(f"objects/{n}/height_m", poses[n][2])
                            if rr is not None:
                                logger.value("scene/objects", rr.Points3D(
                                    [poses[n][:3] for n in movable], radii=[sizes[n] for n in movable],
                                    labels=movable))

                        log(send)
                    if render and tick % IMAGE_EVERY == 0:
                        def frame():
                            img = antioch.capture_viewport()
                            if img is not None and np.asarray(img).ndim == 3:
                                logger.image("camera/rgb", np.asarray(img)[..., :3].astype("uint8"))

                        log(frame)
                    if traces is not None and tick % every == 0:
                        traces.write(json.dumps({
                            "id": trial["id"], "t": round(tick * DT, 4), "wp": i,
                            "q": to_mj(robot.get_dof_positions().numpy()[0, indices]),
                            "target": [round(float(v), 5) for v in prev + (goal - prev) * s],
                            "objects": {n: [round(v, 5) for v in poses[n]] for n in movable}}) + "\n")
                    tick += 1
                prev = goal
                log(lambda trial=trial, i=i: logger.info(f"trial {trial['id']}: waypoint {i} done", path="events"))
                if render and (i % 8 in (3, 4) or i == len(trial["waypoints"]) - 1):
                    img = antioch.capture_viewport()
                    if img is not None and np.asarray(img).ndim == 3:
                        shots.append(np.asarray(img)[..., :3])
            for n in names:
                meas[n]["final"] = pose5(n)
                meas[n]["max_z"] = max(meas[n]["max_z"], meas[n]["final"][2])
            file.write(json.dumps({"id": trial["id"], "objects": meas}) + "\n")
            file.flush()
            n_rows += 1
            if shots:  # picture strip: frames can differ in size (the viewport resizes), so scale to one height
                try:
                    from PIL import Image

                    ims = [Image.fromarray(np.asarray(sh).astype("uint8")) for sh in shots]
                    ims = [im.resize((max(1, round(im.width * 360 / im.height)), 360)) for im in ims]
                    strip = Image.new("RGB", (sum(im.width for im in ims), 360))
                    x0 = 0
                    for im in ims:
                        strip.paste(im.convert("RGB"), (x0, 0))
                        x0 += im.width
                    path = out / f"trial_{trial['id']:04d}.png"
                    strip.save(path)
                    run.add_artifact(path, description=f"trial {trial['id']}: closed | lifted | ... | finished")
                except Exception as exc:
                    problems.append(f"picture strip for trial {trial['id']}: {exc}"[:300])
    run.add_artifact(out / "trials.jsonl", description="Per trial: every object's initial/final pose and peak height")
    if traces is not None:
        traces.close()
        run.add_artifact(out / "traces.jsonl", description="Trajectories: joints, targets, object poses")
    if tel["error"]:
        problems.append(f"telemetry stopped: {tel['error']}")
    if problems:
        (out / "problems.txt").write_text("\n".join(problems))
        run.add_artifact(out / "problems.txt")
    run.add_results({"trials": n_rows, "objects": len(objs), "telemetry_ok": not tel["error"],
                     "seconds_per_trial": (time.monotonic() - started) / max(n_rows, 1),
                     "clipped_targets": issues["clipped"], "mass_not_set": issues["mass"],
                     "friction_not_set": issues["friction"]})
    run.check("every trial ran", n_rows == len(spec["trials"]))
    run.check("object mass and friction were applied", issues["mass"] == 0 and issues["friction"] == 0)

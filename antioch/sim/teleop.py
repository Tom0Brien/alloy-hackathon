"""Leader-to-simulation teleoperation with measured state/action demonstrations."""

import antioch

from so101.episodes import Episodes
from so101.recording import dof_indices, to_sim
from so101.transport import TeleopServer

DT = 1 / 60


@antioch.scenario(tags=["so101", "teleop"], config=antioch.SimulationConfig(physics_dt=DT, render_dt=DT))
def so101_live_teleop(
    run: antioch.ScenarioRun,
    robot_asset: str = "robots/so101-follower",
    robot_version: str = "v2",
    listen_port: int = antioch.param(56321, ge=1024, le=65535),
    max_seconds: float = antioch.param(600.0, ge=5, le=3600),
    stale_seconds: float = antioch.param(0.5, ge=0.1, le=2),
    seed: int = 7,
) -> None:
    import random
    import time
    import zipfile
    from pathlib import Path
    from uuid import uuid4

    import numpy as np
    from isaacsim.core.api.objects import DynamicCuboid
    from isaacsim.core.experimental.prims import Articulation
    from isaacsim.core.utils.viewports import set_camera_view
    from pxr import Usd, UsdLux, UsdPhysics

    world = antioch.world()
    stage = antioch.stage()
    world.scene.add_ground_plane()
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(1500)
    antioch.load_asset(robot_asset, prim_path="/World/so101", version=robot_version)
    cube = world.scene.add(
        DynamicCuboid(
            prim_path="/World/cube",
            name="cube",
            position=np.array([0.2, 0, 0.02]),
            size=0.04,
            mass=0.04,
            color=np.array([0.15, 0.6, 0.25]),
        )
    )
    world.reset()
    roots = [
        str(p.GetPath())
        for p in Usd.PrimRange(stage.GetPrimAtPath("/World/so101"))
        if p.HasAPI(UsdPhysics.ArticulationRootAPI)
    ]
    if len(roots) != 1:
        raise ValueError(f"expected one articulation, found {roots}")
    robot = Articulation(roots[0])
    indices = dof_indices(list(robot.dof_names))
    lower, upper = (a.numpy()[0, indices].tolist() for a in robot.get_dof_limits())
    set_camera_view(eye=[0.75, -0.55, 0.55], target=[0.18, 0, 0.08])
    rng = random.Random(seed)
    output = Path("outputs") / f"teleop-{uuid4().hex}"
    episodes = Episodes(
        output,
        {
            "asset": robot_asset,
            "version": robot_version,
            "fps": 30,
            "physics_dt_s": DT,
            "seed": seed,
            "lower_rad": lower,
            "upper_rad": upper,
        },
    )
    target = robot.get_dof_positions().numpy()[0, indices].copy()
    start = time.monotonic()
    ticks = stale_ticks = rejected_targets = 0
    was_fresh = False
    connection = 0
    logger = antioch.Logger("teleop")
    with TeleopServer(listen_port) as server:
        logger.info("Bridge ready: b begin episode, e save, d discard, r reset cube, q quit")
        try:
            while time.monotonic() - start < max_seconds:
                tick_start = time.monotonic()
                run.raise_if_cancelled()
                row, received, commands, source, current_connection = server.snapshot()
                if current_connection != connection:
                    episodes.finish(save=False)
                    connection = current_connection
                fresh = row is not None and time.monotonic() - received <= stale_seconds
                q = robot.get_dof_positions().numpy()[0, indices].copy()
                if fresh:
                    try:
                        target = np.asarray(to_sim(row, lower, upper))
                    except ValueError:
                        fresh = False
                        rejected_targets += 1
                stop_requested = False
                for command in commands:
                    if command == "start" and fresh and episodes.rows is None:
                        episodes.start(source)
                        logger.info("Recording episode")
                    elif command == "save":
                        saved = episodes.finish(save=True)
                        logger.info(f"Saved {saved}" if saved else "No complete episode to save")
                    elif command in {"discard", "reset"}:
                        episodes.finish(save=False)
                        if command == "reset":
                            cube.set_world_pose(
                                np.array([rng.uniform(0.16, 0.24), rng.uniform(-0.08, 0.08), 0.025])
                            )
                            cube.set_linear_velocity(np.zeros(3))
                            cube.set_angular_velocity(np.zeros(3))
                    elif command == "stop":
                        stop_requested = True
                        break
                # Honor an explicit save received before a disconnect/stop, then
                # discard anything still open. Never add samples after input goes stale.
                if not fresh:
                    stale_ticks += 1
                    if was_fresh:
                        target = q.copy()  # hold measured pose once, not the last remote goal
                    episodes.finish(save=False)
                was_fresh = fresh
                if stop_requested:
                    break
                if fresh and ticks % 2 == 0:
                    episodes.add(q, target, cube.get_world_pose()[0], ticks * DT, time.monotonic() - start)
                robot.set_dof_position_targets([target], dof_indices=indices)
                world.step(render=True)
                ticks += 1
                # Never speed through a backlog after rendering or network delays.
                time.sleep(max(0, DT - (time.monotonic() - tick_start)))
        finally:
            episodes.finish(save=False)
            if episodes.files:
                archive = output / "demonstrations.zip"
                with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as file:
                    for path in episodes.files:
                        file.write(path, path.name)
                run.add_artifact(
                    archive, name="demonstrations.zip", description="Explicitly saved state/action episodes"
                )
            run.add_results(
                {
                    "leader_frames": server.frames,
                    "connections": server.connections,
                    "protocol_rejections": server.rejected,
                    "invalid_targets": rejected_targets,
                    "stale_ticks": stale_ticks,
                    "saved_episodes": len(episodes.files),
                    "discarded_episodes": episodes.discarded,
                    "ticks": ticks,
                }
            )
    run.check("received leader frames", server.frames > 0)
    run.check("valid joint targets", rejected_targets == 0)

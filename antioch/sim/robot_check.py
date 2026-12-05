"""Bounded model check: load the SO-101, move through physics and save a review image."""

import antioch

from so101.recording import KEYS, dof_indices, to_sim


@antioch.scenario(
    tags=["so101", "validation"],
    capture=False,
    config=antioch.SimulationConfig(physics_dt=1 / 120, render_dt=1 / 120, viewport_updates=True),
)
def so101_model_check(
    run: antioch.ScenarioRun,
    robot_asset: str = "robots/so101-follower",
    robot_version: str = "v2",
) -> None:
    from pathlib import Path

    import numpy as np
    from isaacsim.core.experimental.prims import Articulation
    from isaacsim.core.utils.viewports import set_camera_view
    from PIL import Image
    from pxr import Usd, UsdLux, UsdPhysics

    world = antioch.world()
    stage = antioch.stage()
    world.scene.add_ground_plane()
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(800)
    antioch.load_asset(robot_asset, prim_path="/World/so101", version=robot_version)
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
    lower, upper = (a.numpy()[0, indices].tolist() for a in robot.get_dof_limits())
    initial = to_sim({**dict.fromkeys(KEYS, 0), "gripper.pos": 30}, lower, upper)
    robot.set_dof_positions([initial], dof_indices=indices)
    robot.set_dof_velocities(np.zeros((1, 6)), dof_indices=indices)
    target = initial.copy()
    target[0] = 0.15
    robot.set_dof_position_targets([target], dof_indices=indices)
    set_camera_view(eye=[0.6, -0.5, 0.45], target=[0.1, 0, 0.12])
    antioch.capture_viewport()  # discard the initial pre-scene frame
    trajectory = []
    for tick in range(240):
        run.raise_if_cancelled()
        world.step(render=True)
        trajectory.append(robot.get_dof_positions().numpy()[0, indices].tolist())
    measured = np.asarray(trajectory)
    error = float(abs(measured[-1, 0] - target[0]))
    run.add_results(
        {
            "dof_names": list(robot.dof_names),
            "shoulder_target_rad": target[0],
            "shoulder_measured_rad": float(measured[-1, 0]),
            "shoulder_error_rad": error,
        }
    )
    run.check("six named joints available", len(indices) == 6)
    run.check("finite measured trajectory", bool(np.isfinite(measured).all()))
    run.check("shoulder moved through physics", float(measured[-1, 0] - initial[0]) > 0.05)
    run.check("shoulder tracked target", error < 0.05)
    output = Path("outputs/model-check")
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "trajectory.npy", measured)
    run.add_artifact(output / "trajectory.npy")
    frame = None
    for _ in range(120):
        world.step(render=True)
        candidate = antioch.capture_viewport()
        if candidate is not None and np.asarray(candidate).ndim == 3:
            frame = np.asarray(candidate)[..., :3]
            if frame.size and frame.std() > 5:
                break
    run.check("review frame captured", frame is not None and frame.size > 0 and float(frame.std()) > 5)
    if frame is not None and frame.size:
        Image.fromarray(frame.astype("uint8")).save(output / "so101.png")
        run.add_artifact(
            output / "so101.png", description="Visual review; not a calibrated hardware comparison"
        )

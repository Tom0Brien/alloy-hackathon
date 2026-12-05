"""First cloud run: procedural geometry, with no catalog dependencies."""

import antioch


@antioch.scenario(tags=["smoke"], config=antioch.SimulationConfig(physics_dt=1 / 60, render_dt=1 / 60))
def falling_cube(run: antioch.ScenarioRun) -> None:
    import numpy as np
    from isaacsim.core.api.objects import DynamicCuboid
    from isaacsim.core.utils.viewports import set_camera_view
    from pxr import UsdLux

    world = antioch.world()
    world.scene.add_ground_plane()
    UsdLux.DomeLight.Define(antioch.stage(), "/World/Light").CreateIntensityAttr(1500)
    cube = world.scene.add(
        DynamicCuboid(
            prim_path="/World/Cube",
            name="cube",
            position=np.array([0, 0, 1.0]),
            size=0.1,
            mass=0.1,
            color=np.array([0.2, 0.6, 0.9]),
        )
    )
    world.reset()
    set_camera_view(eye=[1.5, 1.5, 1], target=[0, 0, 0.2])
    heights = []
    for _ in range(180):
        run.raise_if_cancelled()
        world.step(render=True)
        heights.append(float(cube.get_world_pose()[0][2]))
    speed = float(np.linalg.norm(cube.get_linear_velocity()))
    run.add_results({"final_height_m": heights[-1], "final_speed_m_s": speed})
    run.check("cube fell", min(heights) < 0.1)
    run.check("cube rests on ground", abs(heights[-1] - 0.05) < 0.015 and speed < 0.05)

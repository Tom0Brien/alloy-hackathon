"""De-risk the Isaac Sim 6.0.1 Franka stack before the desk task relies on it.

Runs NVIDIA's stock experimental ``FrankaPickPlace`` (ground plane, one cube) and checks the cube
reaches the target. Each step records what it found, so a failed run still says which part broke.
"""

import antioch

FRANKA_EXTENSION_CANDIDATES = (
    "isaacsim.robot.experimental.manipulators.examples",
    "isaacsim.robot.manipulators.examples",
)


def enable_franka_extension(run: antioch.ScenarioRun) -> str | None:
    """Enable the first extension that provides the experimental Franka module; return its ID."""
    import omni.kit.app

    manager = omni.kit.app.get_app().get_extension_manager()
    for ext_id in FRANKA_EXTENSION_CANDIDATES:
        try:
            if manager.set_extension_enabled_immediate(ext_id, True):
                import isaacsim.robot.experimental.manipulators.examples.franka  # noqa: F401

                run.add_result("franka_extension", ext_id)
                return ext_id
        except Exception as error:  # noqa: BLE001 - record and try the next candidate
            run.add_result(f"extension_error.{ext_id}", repr(error))
    return None


@antioch.scenario(
    tags=["probe"],
    config=antioch.SimulationConfig(physics_dt=1 / 60, render_dt=1 / 60),
)
def franka_probe(run: antioch.ScenarioRun, max_steps: int = 600) -> None:
    import numpy as np

    ext_id = enable_franka_extension(run)
    run.check("franka extension enabled", ext_id is not None, detail=str(ext_id))
    if ext_id is None:
        return

    from isaacsim.robot.experimental.manipulators.examples.franka import FrankaPickPlace

    world = antioch.world()
    controller = FrankaPickPlace()
    controller.setup_scene()
    world.reset()
    controller.reset_robot()

    target = np.asarray(controller.target_position, dtype=float)
    steps = 0
    error = None
    try:
        while not controller.is_done() and steps < max_steps:
            run.raise_if_cancelled()
            controller.forward()
            world.step(render=False)
            steps += 1
    except Exception as exc:  # noqa: BLE001 - the failure mode is the result here
        error = repr(exc)
    cube = controller.cube.get_world_poses()[0].numpy()[0]
    distance = float(np.linalg.norm(cube[:2] - target[:2]))
    run.add_results(
        {
            "steps": steps,
            "controller_done": controller.is_done(),
            "cube_final_m": cube.tolist(),
            "target_m": target.tolist(),
            "xy_error_m": distance,
            "error": error,
        }
    )
    run.check("controller ran without exceptions", error is None, detail=str(error))
    run.check("sequence completed", controller.is_done(), detail=f"{steps} steps")
    run.check("cube placed near target", distance < 0.05, detail=f"{distance:.3f} m")

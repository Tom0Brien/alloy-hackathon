"""Measure Isaac's Ridgeback + Franka mobile manipulator before the mobile desk task relies on it.

Records joint and link names, the Jacobian layout, the robot's footprint and arm-mount height, and
checks that (1) ramped position targets on the virtual base joints drive the base, and (2) damped
least-squares IK on the arm joints alone reaches a top-down pose in front of the robot.
"""

import antioch

RIDGEBACK_FRANKA_USD = "/Isaac/Robots/Clearpath/RidgebackFranka/ridgeback_franka.usd"
BASE_DOFS = ("dummy_base_prismatic_x_joint", "dummy_base_prismatic_y_joint", "dummy_base_revolute_z_joint")
ARM_DOFS = tuple(f"panda_joint{i}" for i in range(1, 8))
FINGER_DOFS = ("panda_finger_joint1", "panda_finger_joint2")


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


def dls_step(jacobian, pos, quat, goal_pos, goal_quat, damping=0.05):
    """Joint deltas for the given Jacobian columns (6 x n) toward a goal pose (quaternions w, x, y, z)."""
    import numpy as np

    q_err = quat_mul(np.asarray(goal_quat), np.asarray(quat) * np.array([1, -1, -1, -1]))
    error = np.concatenate([np.asarray(goal_pos) - np.asarray(pos), q_err[1:] * np.sign(q_err[0])])
    jt = jacobian.T
    return jt @ np.linalg.solve(jacobian @ jt + np.eye(6) * damping**2, error)


@antioch.scenario(tags=["probe"], config=antioch.SimulationConfig(physics_dt=1 / 60, render_dt=1 / 60))
def mobile_probe(run: antioch.ScenarioRun) -> None:
    import numpy as np
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.storage.native import get_assets_root_path
    from pxr import Usd, UsdGeom, UsdLux

    world = antioch.world()
    stage = antioch.stage()
    world.scene.add_ground_plane()
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(1500)
    usd = get_assets_root_path() + RIDGEBACK_FRANKA_USD
    stage.DefinePrim("/World/robot", "Xform").GetReferences().AddReference(usd)
    run.add_result("usd", usd)

    roots = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/robot")):
        if prim.HasAPI("PhysicsArticulationRootAPI") or "PhysicsArticulationRootAPI" in prim.GetAppliedSchemas():
            roots.append(str(prim.GetPath()))
    run.add_result("articulation_roots", roots)
    robot = Articulation(roots[0] if roots else "/World/robot")
    world.reset()

    names = list(robot.dof_names)
    run.add_results(
        {
            "dof_names": names,
            "link_names": list(robot.link_names),
            "jacobian_shape": list(robot.jacobian_matrix_shape),
            "dof_types": [str(t) for t in robot.dof_types],
        }
    )
    missing = [n for n in (*BASE_DOFS, *ARM_DOFS, *FINGER_DOFS) if n not in names]
    run.check("expected base, arm and finger joints", not missing, detail=str(missing))
    if missing:
        return
    base_idx = [names.index(n) for n in BASE_DOFS]
    arm_idx = [names.index(n) for n in ARM_DOFS]
    finger_idx = [names.index(n) for n in FINGER_DOFS]
    links = list(robot.link_names)
    hand = RigidPrim(f"{roots[0] if roots else '/World/robot'}/panda_hand")
    link0 = RigidPrim(f"{roots[0] if roots else '/World/robot'}/panda_link0")

    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    box = bounds.ComputeWorldBound(stage.GetPrimAtPath("/World/robot")).ComputeAlignedRange()
    for _ in range(30):
        world.step(render=False)
    run.add_results(
        {
            "robot_bounds_min_m": list(box.GetMin()),
            "robot_bounds_max_m": list(box.GetMax()),
            "arm_link0_m": link0.get_world_poses()[0].numpy()[0].round(4).tolist(),
            "hand_initial_m": hand.get_world_poses()[0].numpy()[0].round(4).tolist(),
            "dof_positions_initial": robot.get_dof_positions().numpy()[0].round(4).tolist(),
        }
    )

    # (1) Base: stiff position drives on the virtual joints, ramped targets.
    robot.set_dof_gains(stiffnesses=[1e6] * 3, dampings=[1e5] * 3, dof_indices=base_idx)
    start = robot.get_dof_positions().numpy()[0][base_idx]
    goal = start + np.array([0.6, 0.3, 0.5])
    for k in range(1, 181):
        robot.set_dof_position_targets(start + (goal - start) * min(1.0, k / 150), dof_indices=base_idx)
        world.step(render=False)
    reached = robot.get_dof_positions().numpy()[0][base_idx]
    base_error = float(np.max(np.abs(reached - goal)))
    run.add_results({"base_goal": goal.round(4).tolist(), "base_reached": reached.round(4).tolist()})
    run.check("base follows ramped position targets", base_error < 0.02, detail=f"{base_error:.4f}")

    # (2) Arm IK on arm columns only, base held.
    link_index = links.index("panda_hand")
    jac_rows = link_index - 1 if robot.jacobian_matrix_shape[0] == len(links) - 1 else link_index
    run.add_result("hand_jacobian_row", jac_rows)
    l0 = link0.get_world_poses()[0].numpy()[0]
    yaw = float(reached[2])
    forward = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    targets = {
        "front_0.5m_low": l0 + forward * 0.5 + np.array([0, 0, 0.15]),
        "front_0.65m_low": l0 + forward * 0.65 + np.array([0, 0, 0.15]),
        "front_0.4m_high": l0 + forward * 0.4 + np.array([0, 0, 0.35]),
    }
    down = np.array([0.0, 1.0, 0.0, 0.0])
    ik_errors = {}
    for name, target in targets.items():
        for _ in range(240):
            q = robot.get_dof_positions().numpy()[0]
            jac = robot.get_jacobian_matrices().numpy()[0, jac_rows][:, arm_idx]
            pos, quat = (a.numpy()[0] for a in hand.get_world_poses())
            q_arm = q[arm_idx] + dls_step(jac, pos, quat, target, down)
            robot.set_dof_position_targets(q_arm, dof_indices=arm_idx)
            robot.set_dof_position_targets(reached, dof_indices=base_idx)
            world.step(render=False)
        pos = hand.get_world_poses()[0].numpy()[0]
        ik_errors[name] = round(float(np.linalg.norm(pos - target)), 4)
    run.add_results({"ik_errors_m": ik_errors, "arm_link0_after_m": l0.round(4).tolist()})
    run.check("arm IK reaches 0.5 m front pose", ik_errors["front_0.5m_low"] < 0.02, detail=str(ik_errors))

    robot.set_dof_position_targets([0.0, 0.0], dof_indices=finger_idx)
    for _ in range(30):
        world.step(render=False)
    run.add_result("fingers_closed", robot.get_dof_positions().numpy()[0][finger_idx].round(4).tolist())

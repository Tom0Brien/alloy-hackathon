"""Measure the workcell and test its support surface in native Isaac physics."""

import antioch


@antioch.scenario(
    tags=["workcell", "validation"],
    capture=False,
    config=antioch.SimulationConfig(
        physics_dt=1 / 120, render_dt=1 / 120, stream=True, viewport_updates=True
    ),
)
def so101_workcell_check(
    run: antioch.ScenarioRun,
    version: str = "1.0.1",
) -> None:
    import hashlib
    import json
    from pathlib import Path

    import numpy as np
    from isaacsim.core.api.objects import DynamicCuboid
    from PIL import Image
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics

    world = antioch.world()
    stage = antioch.stage()
    root_path = "/World/Workcell"
    source = Path(antioch.fetch_asset("hackathon/so101-workcell", version=version))
    root = antioch.load_asset("hackathon/so101-workcell", prim_path=root_path, version=version)
    world.scene.add_ground_plane()
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(1500)
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    transforms = UsdGeom.XformCache()
    measured = {}
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdGeom.Cube):
            box = bounds.ComputeWorldBound(prim).ComputeAlignedRange()
            measured[prim.GetName()] = {
                "center_m": list(transforms.GetLocalToWorldTransform(prim).Transform(Gf.Vec3d(0))),
                "min_m": list(box.GetMin()),
                "max_m": list(box.GetMax()),
                "size_m": list(box.GetSize()),
                "collider": prim.HasAPI(UsdPhysics.CollisionAPI),
                "rigid_body": prim.HasAPI(UsdPhysics.RigidBodyAPI),
                "xform_order": list(UsdGeom.Xformable(prim).GetXformOpOrderAttr().Get()),
            }
    run.check(
        "meter units and Z up",
        UsdGeom.GetStageMetersPerUnit(stage) == 1 and UsdGeom.GetStageUpAxis(stage) == "Z",
    )
    run.check(
        "five static box colliders",
        len(measured) == 5 and all(x["collider"] and not x["rigid_body"] for x in measured.values()),
    )
    top = measured["Tabletop"]
    run.check(
        "tabletop dimensions 600 by 500 by 40 mm",
        bool(np.allclose(top["size_m"], [0.6, 0.5, 0.04], atol=1e-6)),
    )
    run.check("tabletop surface at 420 mm", abs(top["max_m"][2] - 0.42) < 1e-6, detail=str(top["max_m"][2]))
    expected_xy = [(-0.27, -0.22), (-0.27, 0.22), (0.27, -0.22), (0.27, 0.22)]
    leg_errors = []
    for i, (x, y) in enumerate(expected_xy, 1):
        leg = measured[f"Leg_{i}"]
        leg_errors.append(float(np.max(np.abs(np.asarray(leg["center_m"]) - [x, y, 0.2]))))
    run.check("legs at four intended corners", max(leg_errors) < 1e-6, detail=str(leg_errors))
    run.check("leg feet on ground", all(abs(measured[f"Leg_{i}"]["min_m"][2]) < 1e-6 for i in range(1, 5)))

    probes = []
    for i, (x, y) in enumerate((x, y) for x in [-0.22, 0, 0.22] for y in [-0.17, 0, 0.17]):
        cube = world.scene.add(
            DynamicCuboid(
                prim_path=f"/World/Probe_{i}",
                name=f"probe_{i}",
                position=np.array([x, y, 0.7]),
                size=0.04,
                mass=0.04,
                color=np.array([0.1, 0.65, 0.25]),
            )
        )
        probes.append(cube)
    outside = world.scene.add(
        DynamicCuboid(
            prim_path="/World/Outside",
            name="outside",
            position=np.array([0.45, 0, 0.7]),
            size=0.04,
            mass=0.04,
            color=np.array([0.8, 0.2, 0.1]),
        )
    )
    world.reset()
    heights = []
    for tick in range(480):
        run.raise_if_cancelled()
        world.step(render=False)
        heights.append([float(p.get_world_pose()[0][2]) for p in probes])
    positions = [p.get_world_pose()[0].tolist() for p in probes]
    speeds = [float(np.linalg.norm(p.get_linear_velocity())) for p in probes]
    errors = [abs(p[2] - 0.44) for p in positions]
    run.check(
        "nine cubes supported at 440 mm center height",
        max(errors) < 0.002,
        detail=str([p[2] for p in positions]),
    )
    run.check("supported cubes settled", max(speeds) < 0.01, detail=str(speeds))
    run.check(
        "cubes remained supported for final second",
        bool(np.max(np.abs(np.asarray(heights[-120:]) - 0.44)) < 0.002),
    )
    outside_z = float(outside.get_world_pose()[0][2])
    run.check("outside cube falls to ground", abs(outside_z - 0.02) < 0.002, detail=str(outside_z))
    output = Path("outputs/workcell-check")
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "asset": "hackathon/so101-workcell",
        "version": version,
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "geometry": measured,
        "cube_final_positions_m": positions,
        "cube_final_speeds_m_s": speeds,
        "outside_cube_center_z_m": outside_z,
    }
    (output / "measurements.json").write_text(json.dumps(report, indent=2))
    run.add_artifact(output / "measurements.json")
    run.add_results(
        {
            "tabletop_center_z_m": top["center_m"][2],
            "surface_height_m": top["max_m"][2],
            "max_leg_center_error_m": max(leg_errors),
            "max_supported_cube_error_m": max(errors),
            "sha256": report["sha256"],
            "tested_seconds": 4.0,
        }
    )
    # A dedicated headless render product avoids dependence on a GUI viewport.
    import omni.replicator.core as rep

    world.pause()
    rep.orchestrator.set_capture_on_play(False)
    camera = UsdGeom.Camera.Define(stage, "/World/ReviewCamera")
    camera.CreateFocalLengthAttr(35)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100))
    camera_transform = UsdGeom.Xformable(camera).AddTransformOp()
    product = rep.create.render_product(str(camera.GetPath()), (960, 720))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
    rgb.attach([product])
    try:
        for name, eye in [("perspective", [0.95, -1.2, 0.9]), ("front", [0, -1.5, 0.55])]:
            camera_transform.Set(
                Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(0, 0, 0.22), Gf.Vec3d(0, 0, 1)).GetInverse()
            )
            frame = None
            for _ in range(3):
                run.raise_if_cancelled()
                world.render()
                rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=True)
                array = np.asarray(rgb.get_data())
                if array.ndim == 3 and array.shape[-1] >= 3 and array.size:
                    frame = array[..., :3].copy()
            run.check(f"{name} image captured", frame is not None)
            if frame is not None:
                path = output / f"{name}.png"
                Image.fromarray(frame.astype("uint8")).save(path)
                run.add_artifact(
                    path, description=f"{name} view; inspect geometry separately from physics checks"
                )
    finally:
        rgb.detach([product])
        product.destroy()

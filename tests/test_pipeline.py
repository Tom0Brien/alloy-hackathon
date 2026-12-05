import dataclasses
import json
from pathlib import Path

import pytest
from pxr import Usd, UsdPhysics

import pipeline.spec as spec_module
from pipeline.build_scene import roles, scene_version, write_scene
from pipeline.spec import load_spec

SPEC = "specs/simple_desk.json"


def test_example_spec_loads():
    spec = load_spec(SPEC)
    assert spec.name == "simple-desk"
    assert len(spec.cans) == 3


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d["cans"].append({"position": [0.7, 0.0]}), "not fully on the desk"),
        (lambda d: d["cans"].append({"position": [-0.56, -0.05]}), "outside its reach"),
        (lambda d: d["cans"].append({"position": [0.5, 0.0]}), "outside its reach"),
        (lambda d: d["cans"].append({"position": [-0.42, 0.25]}), "overlaps the bin"),
        (lambda d: d["cans"].append({"position": [-0.35, -0.15]}), "overlap"),
        (lambda d: d["robot_mount"].update(position=[-0.6, 0.0]), "off the desk"),
        (lambda d: d["robot_mount"].update(position=[-1.2, 0.0]), "within 0.2 m"),
        (lambda d: d["cans"][0].update(mass=0), "positive"),
    ],
)
def test_spec_rejects_unfair_layouts(tmp_path, mutate, message):
    data = json.loads(Path(SPEC).read_text())
    mutate(data)
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=message):
        load_spec(path)


def test_scene_has_contract_roles_and_physics(tmp_path):
    path, _ = write_scene(load_spec(SPEC), tmp_path)
    found = roles(path)
    assert found["support"] == ["/Scene/Desk"]
    assert found["robot_base"] == ["/Scene/RobotMount"]
    assert found["goal"] == ["/Scene/Bin"]
    assert len(found["target"]) == 3

    stage = Usd.Stage.Open(str(path))
    assert stage.GetDefaultPrim().GetPath() == "/Scene"
    for can_path in found["target"]:
        prim = stage.GetPrimAtPath(can_path)
        assert prim.HasAPI(UsdPhysics.RigidBodyAPI) and prim.HasAPI(UsdPhysics.CollisionAPI)
        assert UsdPhysics.MassAPI(prim).GetMassAttr().Get() == pytest.approx(0.015)
    top = stage.GetPrimAtPath("/Scene/Desk/Top")
    assert top.HasAPI(UsdPhysics.CollisionAPI) and not top.HasAPI(UsdPhysics.RigidBodyAPI)
    pedestal = stage.GetPrimAtPath("/Scene/Pedestal")
    assert pedestal.HasAPI(UsdPhysics.CollisionAPI)
    goal = stage.GetPrimAtPath("/Scene/Bin")
    assert goal.GetCustomDataByKey("task:goal_min")[2] == pytest.approx(0.45)
    assert goal.GetCustomDataByKey("task:goal_max")[2] == pytest.approx(0.45 + 0.008 + 0.12)


def test_desk_top_and_mount_heights(tmp_path):
    from pxr import UsdGeom

    path, _ = write_scene(load_spec(SPEC), tmp_path)
    stage = Usd.Stage.Open(str(path))
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    desk = bounds.ComputeWorldBound(stage.GetPrimAtPath("/Scene/Desk")).ComputeAlignedRange()
    assert desk.GetMax()[2] == pytest.approx(0.45)
    assert desk.GetMin()[2] == pytest.approx(0.0, abs=1e-6)
    mount = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath("/Scene/RobotMount"))
    assert mount.ExtractTranslation()[2] == pytest.approx(0.45)
    pedestal = bounds.ComputeWorldBound(stage.GetPrimAtPath("/Scene/Pedestal")).ComputeAlignedRange()
    assert pedestal.GetMax()[0] < desk.GetMin()[0]  # stands off the desk


def test_version_is_content_hash(tmp_path):
    spec = load_spec(SPEC)
    a, va = write_scene(spec, tmp_path / "a")
    _, vb = write_scene(spec, tmp_path / "b")
    assert va == vb == scene_version(a) and va.startswith("sha-")
    moved = dataclasses.replace(spec, cans=spec.cans[:2])
    _, vc = write_scene(moved, tmp_path / "c")
    assert vc != va


def test_scenario_contract_matches_pipeline():
    import sim.clear_desk as scenario

    for name in ["ROLE_KEY", "ROLE_SUPPORT", "ROLE_TARGET", "ROLE_GOAL", "ROLE_ROBOT_BASE", "GOAL_MIN_KEY", "GOAL_MAX_KEY"]:
        assert getattr(scenario, name) == getattr(spec_module, name), name


def test_spread_drop_points_are_distinct_and_inside_the_opening():
    import sim.clear_desk as scenario

    goal_min, goal_max = (-0.55, 0.12, 0.45), (-0.29, 0.38, 0.58)
    points = [scenario.drop_point(i, goal_min, goal_max, "spread") for i in range(4)]
    assert len(set(points)) == 4
    for x, y in points:
        assert goal_min[0] + 0.0265 < x < goal_max[0] - 0.0265
        assert goal_min[1] + 0.0265 < y < goal_max[1] - 0.0265
    assert scenario.drop_point(3, goal_min, goal_max, "center") == pytest.approx((-0.42, 0.25))

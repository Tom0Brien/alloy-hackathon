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
        (lambda d: d["cans"].append({"position": [-0.45, 0.0]}), "outside its reach"),
        (lambda d: d["cans"].append({"position": [-0.45, 0.28]}), "overlaps the bin"),
        (lambda d: d["cans"].append({"position": [-0.1, -0.1]}), "overlap"),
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
    desk = stage.GetPrimAtPath("/Scene/Desk")
    assert desk.HasAPI(UsdPhysics.CollisionAPI) and not desk.HasAPI(UsdPhysics.RigidBodyAPI)
    goal = stage.GetPrimAtPath("/Scene/Bin")
    assert goal.GetCustomDataByKey("task:goal_min")[2] == pytest.approx(0.75)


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

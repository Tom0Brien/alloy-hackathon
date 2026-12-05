import dataclasses
import itertools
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


def test_clutter_with_the_same_class_gets_distinct_prims(tmp_path):
    # Ingest names clutter blocks by class, so two "other" objects arrive with the same name.
    data = json.loads(Path(SPEC).read_text())
    half_x, half_y = (s / 2 for s in data["desk"]["size"])
    top = data["desk"]["height"]
    data["clutter"] = [
        {"name": "other", "min": [half_x - 0.12, half_y - 0.12, top], "max": [half_x - 0.04, half_y - 0.04, top + 0.05]},
        {"name": "other", "min": [half_x - 0.24, half_y - 0.12, top], "max": [half_x - 0.16, half_y - 0.04, top + 0.05]},
    ]
    spec_path = tmp_path / "dup.json"
    spec_path.write_text(json.dumps(data))
    path, _ = write_scene(load_spec(spec_path), tmp_path)
    assert len(roles(path)["clutter"]) == 2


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

    for name in [
        "ROLE_KEY", "ROLE_SUPPORT", "ROLE_TARGET", "ROLE_GOAL", "ROLE_ROBOT_BASE", "GOAL_MIN_KEY", "GOAL_MAX_KEY",
        "ROBOT_TYPE_KEY", "ROLE_CLUTTER", "ROLE_OBSTACLE",
    ]:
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


MOBILE_SPEC = "specs/mobile_desk.json"


def test_mobile_spec_loads_and_selects_mobile_scenario(tmp_path):
    spec = load_spec(MOBILE_SPEC)
    assert spec.mobile and spec.scenario == "clear_desk_mobile"
    path, _ = write_scene(spec, tmp_path)
    stage = Usd.Stage.Open(str(path))
    mount = stage.GetPrimAtPath("/Scene/RobotMount")
    assert mount.GetCustomDataByKey("task:robot") == "compact_franka"
    assert load_spec("specs/mobile_desk_ridgeback.json").scenario == "clear_desk_mobile"
    assert not stage.GetPrimAtPath("/Scene/Pedestal")
    goal = stage.GetPrimAtPath("/Scene/Bin")
    assert goal.GetCustomDataByKey("task:goal_min")[2] == pytest.approx(0.0)  # floor bin
    assert load_spec(SPEC).scenario == "clear_desk"


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda d: d["cans"].append({"position": [0.0, 0.0]}), "outside the arm's reach"),
        (lambda d: d["bin"].update(center=[0.9, 0.0]), "clear of the desk"),
        (lambda d: d["robot"].update(start=[-0.9, 0.0, 0.0]), "start clear of the desk"),
    ],
)
def test_mobile_spec_rejects_unfair_layouts(tmp_path, mutate, message):
    data = json.loads(Path(MOBILE_SPEC).read_text())
    mutate(data)
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=message):
        load_spec(path)


def test_route_goes_around_the_desk():
    import sim.clear_desk as scenario

    desk = (-1.3, -1.1, 1.3, 1.1)  # desk inflated by the base radius
    path, ok = scenario.plan_route((-2.0, 0.0), (2.0, 0.0), [desk])
    assert ok and len(path) >= 2
    points = [(-2.0, 0.0), *path]
    for a, b in itertools.pairwise(points):
        assert scenario.segment_clear(a, b, [desk])


def test_desk_approach_parks_square_on_to_nearest_edge():
    import math

    import sim.clear_desk as scenario

    desk = (-0.6, -0.4, 0.6, 0.4)
    pre, pose, yaw, edge = scenario.desk_approach((-0.3, -0.25), desk)
    assert edge == "y-"
    assert yaw == pytest.approx(math.pi / 2)  # facing +y, into the desk
    assert pose[0] == pytest.approx(-0.3) and pose[1] == pytest.approx(-0.4 - 0.52)
    assert scenario.footprint_gap(pose, yaw, desk) == pytest.approx(0.05)
    assert pre[1] < pose[1]


def test_bin_approach_keeps_base_clear_of_desk():
    import sim.clear_desk as scenario

    desk = (-0.6, -0.4, 0.6, 0.4)
    pre, pose, yaw = scenario.bin_approach((1.55, -1.05), (0.17, 0.17), (-0.3, -1.13), desk)
    assert scenario.footprint_gap(pose, yaw, desk) > 0.1
    assert scenario.footprint_gap(pre, yaw, desk) > 0.1


def test_bin_approach_from_desk_side_stays_routable():
    import sim.clear_desk as scenario

    desk = (-0.6, -0.4, 0.6, 0.4)
    inflated = (-1.3, -1.1, 1.3, 1.1)
    pre, _, _ = scenario.bin_approach((1.55, -1.05), (0.17, 0.17), (1.33, -0.12), desk, keep_out=[inflated])
    assert not scenario.inside_rect(pre, inflated)
    _, ok = scenario.plan_route((1.33, -0.12), pre, [inflated])
    assert ok


def test_compact_base_parks_closer_than_ridgeback():
    import sim.clear_desk as scenario

    desk = (-0.6, -0.4, 0.6, 0.4)
    _, compact_pose, _, _ = scenario.desk_approach((-0.3, -0.25), desk, scenario.GEOMETRY["compact_franka"])
    _, ridgeback_pose, _, _ = scenario.desk_approach((-0.3, -0.25), desk, scenario.GEOMETRY["ridgeback_franka"])
    assert compact_pose[1] == pytest.approx(-0.4 - 0.33)
    assert compact_pose[1] > ridgeback_pose[1]


def test_round_base_gap_ignores_yaw():
    import math

    import sim.clear_desk as scenario

    compact = scenario.GEOMETRY["compact_franka"]
    desk = (-0.6, -0.4, 0.6, 0.4)
    for yaw in (0.0, math.pi / 4, 1.0):
        assert scenario.footprint_gap((0.0, -0.73), yaw, desk, compact) == pytest.approx(0.05)


def test_resend_conflict_is_recognised():
    from pipeline.__main__ import resend_conflict_invocation

    message = ("submission replay changes the member at position 0: idempotency key "
               "'c21ea1219381426cb537d33c8938b958:scenario:0' belongs to another scenario submission")
    assert resend_conflict_invocation(Exception(message)) == "c21ea1219381426cb537d33c8938b958"
    assert resend_conflict_invocation(Exception("conflict: something else")) is None

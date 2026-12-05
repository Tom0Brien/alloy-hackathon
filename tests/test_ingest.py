import json
import math
from pathlib import Path

import pytest
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from pipeline.build_scene import roles
from pipeline.ingest import IngestError, ingest_capture
from pipeline.spec import load_spec, spec_from_dict, spec_to_dict

PROTO = Path("captures/workspace_proto/workspace.usda")
PROTO_SIDECAR = Path("captures/workspace_proto/workspace.ingest.json")


def _bounds(path, prim_path):
    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    return cache.ComputeWorldBound(stage.GetPrimAtPath(prim_path)).ComputeAlignedRange()


def test_prototype_ingests_with_sidecar(tmp_path):
    result = ingest_capture(PROTO, out_dir=tmp_path)
    assert result.scenario == "clear_desk"
    found = roles(result.usd_path)
    assert found["support"] == ["/Scene/Capture/Desktop"]
    assert sorted(found["clutter"]) == ["/Scene/Capture/LaptopBase", "/Scene/Capture/LaptopScreen"]
    assert len(found["target"]) == 3
    desk = _bounds(result.usd_path, "/Scene/Capture/Desktop")
    assert desk.GetMax()[2] == pytest.approx(0.74)  # floor moved to z = 0 from the sidecar desk height
    assert (desk.GetMin()[0] + desk.GetMax()[0]) / 2 == pytest.approx(0.0, abs=1e-6)
    assert (desk.GetMin()[1] + desk.GetMax()[1]) / 2 == pytest.approx(0.0, abs=1e-6)
    assert _bounds(result.usd_path, "/Scene/DeskLegs").GetMin()[2] == pytest.approx(0.0, abs=1e-6)
    assert Usd.Stage.Open(str(result.usd_path)).GetRootLayer().GetCompositionAssetDependencies() == []
    assert any("laptop short side" in w for w in result.warnings)
    assert result.spec.clutter and max(b.max[2] for b in result.spec.clutter) == pytest.approx(0.74 + 0.2156, abs=1e-3)


def test_ingest_is_deterministic(tmp_path):
    a = ingest_capture(PROTO, out_dir=tmp_path / "a")
    b = ingest_capture(PROTO, out_dir=tmp_path / "b")
    assert a.version == b.version


def test_prototype_without_floor_is_rejected(tmp_path):
    empty = tmp_path / "empty.ingest.json"
    empty.write_text("{}")
    with pytest.raises(IngestError, match="no floor is given"):
        ingest_capture(PROTO, sidecar=empty, out_dir=tmp_path)


def test_name_heuristics_without_role_map(tmp_path):
    side = json.loads(PROTO_SIDECAR.read_text())
    del side["roles"]
    path = tmp_path / "side.json"
    path.write_text(json.dumps(side))
    result = ingest_capture(PROTO, sidecar=path, out_dir=tmp_path)
    found = roles(result.usd_path)
    assert found["support"] == ["/Scene/Capture/Desktop"]
    assert len(found["clutter"]) == 2
    assert sum("no labels" in w for w in result.warnings) == 2


def test_can_on_the_laptop_is_rejected(tmp_path):
    side = json.loads(PROTO_SIDECAR.read_text())
    side["targets"].append({"position": [0.65, 0.22]})  # on the laptop base
    path = tmp_path / "side.json"
    path.write_text(json.dumps(side))
    with pytest.raises(IngestError, match="overlaps clutter"):
        ingest_capture(PROTO, sidecar=path, out_dir=tmp_path)


def _labelled_capture(path: Path, yaw_deg: float = 20.0) -> Path:
    """A capture written the way docs/scene-interface.md asks: floor at z = 0, labels, a can prim."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Room")
    stage.SetDefaultPrim(root.GetPrim())
    for key, value in (("desk_eval:schema", "desk-eval/scene@1"), ("capture:id", "t-1"), ("capture:tool", "test"), ("capture:time", "now")):
        root.GetPrim().SetCustomDataByKey(key, value)
    rot = Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw_deg)

    def box(prim_path, center, size, role, cls):
        cube = UsdGeom.Cube.Define(stage, prim_path)
        cube.CreateSizeAttr(1.0)
        m = Gf.Matrix4d().SetScale(Gf.Vec3d(*size)) * Gf.Matrix4d().SetRotate(rot) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*center))
        UsdGeom.Xformable(cube).AddTransformOp().Set(m)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        cube.GetPrim().SetCustomDataByKey("semantic:role", role)
        cube.GetPrim().SetCustomDataByKey("semantic:class", cls)

    centre = Gf.Vec3d(2.0, 1.0, 0)
    box("/Room/Desk", centre + Gf.Vec3d(0, 0, 0.36), (1.2, 0.8, 0.72), "support", "desk")
    mug_at = centre + rot.TransformDir(Gf.Vec3d(0.3, 0.2, 0))
    box("/Room/Mug", mug_at + Gf.Vec3d(0, 0, 0.77), (0.09, 0.09, 0.1), "clutter", "mug")
    box("/Room/Chair", centre + Gf.Vec3d(1.5, 0, 0.45), (0.5, 0.5, 0.9), "obstacle", "chair")
    can = UsdGeom.Cylinder.Define(stage, "/Room/Can_0")
    can.CreateRadiusAttr(0.0265)
    can.CreateHeightAttr(0.135)
    can_at = centre + rot.TransformDir(Gf.Vec3d(-0.4, -0.25, 0))
    UsdGeom.Xformable(can).AddTransformOp().Set(Gf.Matrix4d().SetTranslate(can_at + Gf.Vec3d(0, 0, 0.72 + 0.0675)))
    can.GetPrim().SetCustomDataByKey("semantic:role", "target")
    can.GetPrim().SetCustomDataByKey("semantic:class", "can")
    stage.GetRootLayer().Save()
    return path


def test_labelled_rotated_capture_is_normalised(tmp_path):
    capture = _labelled_capture(tmp_path / "room.usda", yaw_deg=20.0)
    result = ingest_capture(capture, robot="compact_franka", out_dir=tmp_path / "out")
    assert result.scenario == "clear_desk_mobile"
    assert result.spec.desk.size == pytest.approx((1.2, 0.8), abs=1e-3)  # rotated back onto X/Y
    assert result.spec.desk.height == pytest.approx(0.72, abs=1e-6)  # floor at z = 0 kept
    (can,) = result.spec.cans
    assert can.position == pytest.approx((-0.4, -0.25), abs=1e-3)
    assert can.height == pytest.approx(0.135, abs=1e-3)
    assert [b.name for b in result.spec.obstacles] == ["chair"]
    assert [b.name for b in result.spec.clutter] == ["mug"]
    assert result.spec.bin.surface == "floor"
    stage = Usd.Stage.Open(str(result.usd_path))
    captured_can = stage.GetPrimAtPath("/Scene/Capture/Can_0")
    assert not captured_can or not captured_can.IsActive()  # replaced by the rigid stand-in (flatten drops it)
    assert roles(result.usd_path)["target"] == ["/Scene/Cans/Can_0"]
    assert not any("no labels" in w or "capture:" in w for w in result.warnings)


def test_unsupported_schema_is_rejected(tmp_path):
    capture = _labelled_capture(tmp_path / "room.usda")
    stage = Usd.Stage.Open(str(capture))
    stage.GetDefaultPrim().SetCustomDataByKey("desk_eval:schema", "desk-eval/scene@9")
    stage.GetRootLayer().Save()
    with pytest.raises(IngestError, match="not supported"):
        ingest_capture(capture, out_dir=tmp_path / "out")


def test_spec_round_trips_with_clutter(tmp_path):
    spec = ingest_capture(PROTO, out_dir=tmp_path).spec
    again = spec_from_dict(spec_to_dict(spec))
    assert again == spec


def test_hand_written_spec_rejects_can_on_clutter(tmp_path):
    data = json.loads(Path("specs/simple_desk.json").read_text())
    data["clutter"] = [{"name": "laptop", "min": [-0.4, -0.2, 0.45], "max": [-0.3, -0.1, 0.47]}]
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="overlaps clutter"):
        load_spec(path)


def test_clutter_helpers():
    import sim.clear_desk as scenario

    task = {"clutter": [{"name": "laptop", "min": [0.1, -0.5, 0.74], "max": [0.3, -0.24, 0.956]}], "target_heights": [0.135]}
    safe = scenario.clutter_safe_hand_z(task, 0.135)
    assert safe == pytest.approx(0.956 + 0.05 + 0.135 - 0.03 + 0.10)
    assert scenario.clutter_safe_hand_z({"clutter": []}, 0.135) == -math.inf
    # Path-aware: a carry that passes over the laptop must clear it; one well away from it need not.
    assert scenario.clutter_safe_hand_z(task, 0.135, ((0.2, 0.2), (0.2, -0.7))) == pytest.approx(safe)
    assert scenario.clutter_safe_hand_z(task, 0.135, ((-0.5, 0.2), (-0.5, -0.7))) == -math.inf
    seen = {}
    assert scenario.clutter_contacts(task, (0.2, -0.3, 1.05), [(0.0, 0.0, 0.8)], seen, 1.0, 0, "carry") == ["fingertips~laptop"]
    assert scenario.clutter_contacts(task, (0.2, -0.3, 1.5), [(0.0, 0.0, 0.8)], seen, 1.1, 0, "carry") == []
    assert seen["fingertips~laptop"]["phase"] == "carry"


def test_dummy_capture_ingests_exactly(tmp_path):
    """The synthetic stand-in for the image-to-scene pipeline: a labelled desk *group*, rotated 12 deg."""
    import importlib.util

    spec_ = importlib.util.spec_from_file_location("make_dummy_capture", "scripts/make_dummy_capture.py")
    module = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(module)
    capture = module.build(tmp_path / "office.usda")

    result = ingest_capture(capture, robot="compact_franka", out_dir=tmp_path / "out")
    assert result.warnings == []
    assert result.spec.desk.size == pytest.approx((1.4, 0.7), abs=1e-3)
    assert result.spec.desk.height == pytest.approx(0.74, abs=1e-6)
    positions = [v for c in result.spec.cans for v in c.position]
    assert positions == pytest.approx([-0.45, -0.2, -0.1, -0.22, 0.42, -0.18, 0.6, 0.2], abs=1e-3)
    assert [c.radius for c in result.spec.cans] == pytest.approx([0.0265, 0.0265, 0.033, 0.0265], abs=1e-4)
    # The laptop assembly keeps a box per part (base and lid), not one block around both.
    assert sorted(b.name for b in result.spec.clutter) == ["laptop_0", "laptop_1", "mug", "notebook"]
    base, lid = sorted((b for b in result.spec.clutter if b.name.startswith("laptop")), key=lambda b: b.max[2])
    assert base.max[2] < lid.max[2]
    assert sorted(b.name for b in result.spec.obstacles) == ["cabinet", "chair"]
    stage = Usd.Stage.Open(str(result.usd_path))
    rug = stage.GetPrimAtPath("/Scene/Capture/Visual/Rug")
    assert rug and not rug.HasAPI(UsdPhysics.CollisionAPI)

    with pytest.raises(IngestError, match="outside its reach"):  # a 1.4 m desk is too long for a desk-side arm
        ingest_capture(capture, out_dir=tmp_path / "pedestal")

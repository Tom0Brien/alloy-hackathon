"""The capture tools' shared USD export (capture/usd_export.js) must stay ingestible by the pipeline."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from pxr import Usd

from pipeline.build_scene import roles
from pipeline.ingest import IngestError, ingest_capture, is_target, object_class

RESULT = Path("tests/fixtures/capture_result.json")  # a server result: 140 x 70 cm desk, laptop, 3 cans, ...
META = {"deskHeightCm": 74, "captureId": "capture-test", "tool": "capture/server.py (test)",
        "time": "2026-12-05T14:00:00Z", "accepted": True, "revisions": 2}


def export(tmp_path, meta=META) -> Path:
    if shutil.which("node") is None:
        pytest.skip("node is needed to run the capture tool's exporter")
    usda = subprocess.run(
        ["node", "tests/export_capture.js", "capture/usd_export.js", json.dumps(meta)],
        input=RESULT.read_text(), capture_output=True, text=True, check=True,
    ).stdout
    path = tmp_path / "scene.usda"
    path.write_text(usda)
    return path


def test_exported_capture_ingests_with_class_based_roles(tmp_path):
    result = ingest_capture(export(tmp_path), robot="compact_franka", out_dir=tmp_path / "out")
    assert [w for w in result.warnings if "legs" not in w] == []
    assert result.spec.desk.size == pytest.approx((1.4, 0.7))
    assert result.spec.desk.height == pytest.approx(0.74)  # from desk_eval:floor_z
    assert [c.radius for c in result.spec.cans] == pytest.approx([0.0265, 0.0265, 0.033])
    assert sorted(b.name for b in result.spec.clutter) == ["bottle", "laptop", "mug", "notebook"]
    found = roles(result.usd_path)
    assert "/Scene/Capture/Assembly_7" in found["clutter"]  # laptop base + lid stay one object
    stage = Usd.Stage.Open(str(result.usd_path))
    assert stage.GetPrimAtPath("/Scene").GetCustomDataByKey("task:capture")["capture:id"] == "capture-test"


def test_targets_are_the_task_choice(tmp_path):
    capture = export(tmp_path)
    result = ingest_capture(capture, robot="compact_franka", targets=["can", "bottle"], out_dir=tmp_path / "out")
    assert len(result.spec.cans) == 4  # the water bottle is now a target too
    with pytest.raises(IngestError, match="no targets of class"):
        ingest_capture(capture, robot="compact_franka", targets=["banana"], out_dir=tmp_path / "out2")


def test_export_without_desk_height_is_rejected(tmp_path):
    capture = export(tmp_path, {k: v for k, v in META.items() if k != "deskHeightCm"})
    with pytest.raises(IngestError, match="no floor is given"):
        ingest_capture(capture, robot="compact_franka", out_dir=tmp_path / "out")


@pytest.mark.parametrize(
    "name, cls",
    [("Object_1_red_bull_can_1", "red_bull_can"), ("LaptopBase", "laptop"), ("Object_8_laptop_screen", "laptop"),
     ("Desktop", "desk"), ("Assembly_7", "assembly_7")],
)
def test_object_class_from_names(tmp_path, name, cls):
    stage = Usd.Stage.CreateInMemory()
    assert object_class(stage.DefinePrim(f"/{name}", "Xform")) == cls


def test_target_matching_is_by_word():
    assert is_target("red_bull_can", ["can"])
    assert is_target("can", ["can"])
    assert not is_target("candle", ["can"])
    assert not is_target("water_bottle", ["can"])
    assert is_target("water_bottle", ["bottle"])

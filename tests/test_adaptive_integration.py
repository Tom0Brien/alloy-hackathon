"""The adaptive variation generator (adaptive/) must keep working against this checkout's pipeline.

Runs the generator offline on the real reconstructed capture (no network) and the runner's preflight (no
dispatch), so changes to pipeline/spec.py, pipeline/ingest.py or the scene contract that would break the
generator or its Antioch runner fail here.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from pipeline.ingest import ingest_capture

CAPTURE = Path("captures/final-capture/scene.usda")
SIDECAR = Path("captures/final-capture/scene.ingest.json")


def test_real_capture_ingests_with_overrides_and_captured_pedestal(tmp_path):
    result = ingest_capture(CAPTURE, robot="compact_franka", out_dir=tmp_path)
    (can,) = result.spec.cans
    assert can.radius == pytest.approx(0.0265)  # sidecar override: 53 mm slim can, not the 70 mm detection
    assert can.mass == pytest.approx(0.015)
    assert result.spec.desk.height == pytest.approx(0.68)
    assert not any("added legs" in w for w in result.warnings)  # the captured pedestal holds the desk up
    assert any("round desk" in w for w in result.warnings)
    assert [b.name for b in result.spec.obstacles] == ["pedestal"]


def test_generator_and_preflight_offline(tmp_path):
    out = tmp_path / "batch"
    generate = subprocess.run(
        [sys.executable, "-m", "adaptive", str(CAPTURE), str(out), "--team-spec", "pipeline/spec.py",
         "--sidecar", str(SIDECAR), "--robot", "compact_franka", "--task", "Clear the can without clutter contact.",
         "--policy-version", "test", "--count", "8", "--max-factors", "1", "--seed", "18", "--offline"],
        capture_output=True, text=True, check=False,
    )
    assert generate.returncode == 0, generate.stderr
    batch = json.loads((out / "batch.json").read_text())
    assert len(batch["environments"]) == 8
    assert batch["designer"]["source"] == "deterministic testing fallback"
    (control,) = [e for e in batch["environments"] if e["factor"] is None]
    spec = json.loads((out / f"{control['environment_id']}.json").read_text())
    assert spec["cans"][0]["radius"] == pytest.approx(0.0265)

    preflight = subprocess.run(
        [sys.executable, "-m", "adaptive.examples.antioch_pilot", str(out / "batch.json"), "--pipeline-root", "."],
        capture_output=True, text=True, check=False,
    )
    assert preflight.returncode == 0, preflight.stderr
    assert "Verified 8 standalone USDs" in preflight.stdout


def test_generator_calibration_on_real_capture():
    """Junpeng's calibration test (adaptive/tests/test_final_capture.py) on the in-repo capture.

    It imports its own temporary pipeline checkout, which the generator refuses to mix with the one this
    test session has already imported, so it runs in a separate process.
    """
    import os

    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "adaptive/tests/test_final_capture.py", "-p", "no:cacheprovider"],
        env={**os.environ, "FINAL_CAPTURE_USD": str(CAPTURE.resolve())}, capture_output=True, text=True, check=False,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "2 passed" in run.stdout and "skipped" not in run.stdout

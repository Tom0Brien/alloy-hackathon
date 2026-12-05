"""The Antioch → Alloy mission export, on a small synthetic run with one blocked grasp."""

import json
import zipfile

from mcap.reader import make_reader

from pipeline.alloy_export import export_invocation

TASK = {
    "support_top_z": 0.74, "support_min_xy": [-0.8, -0.4], "support_max_xy": [0.8, 0.4],
    "goal_min": [1.2, -1.0, 0.0], "goal_max": [1.5, -0.7, 0.3], "target_heights": [0.13, 0.13],
    "clutter": [{"name": "bottle@B", "min": [0.17, 0.24, 0.74], "max": [0.24, 0.31, 0.98]}],
}
CANS = [[-0.5, 0.0, 0.805], [0.12, 0.25, 0.805]]


def _sample(t, can, phase, hand, cans=CANS):
    return {"t": t, "can": can, "phase": phase, "base": [-1.0, 0.0, 0.0], "hand": hand, "cans": cans}


def _run(tmp_path):
    inv = tmp_path / "outputs" / "inv123"
    run_dir = inv / "run0000abcdef"
    run_dir.mkdir(parents=True)
    samples = [
        _sample(0.1, 0, "descend", [-0.5, 0.0, 0.94]),
        _sample(0.2, 0, "close", [-0.5, 0.0, 0.94]),
        _sample(0.3, 1, "descend", [0.12, 0.25, 0.95]),
        _sample(0.4, 1, "close", [0.12, 0.25, 0.95]),
    ]
    (run_dir / "trajectory.json").write_text(json.dumps({"task": TASK, "samples": samples}))
    with zipfile.ZipFile(run_dir / "video_frames.zip", "w") as z:
        z.writestr("fps.txt", "30")
        for k in range(15):
            z.writestr(f"frame_{k:05d}.jpg", b"\xff\xd8fake" + bytes([k]))
    results = {
        "robot": "compact_franka", "cans_cleared": 1, "cans_total": 2, "sim_seconds": 0.5, "xy_jitter_m": 0.0,
        "cans": [
            {"can": 0, "in_bin": True, "failure_reason": "none", "ik_error_at_grasp_m": 0.006},
            {"can": 1, "in_bin": False, "failure_reason": "unreachable", "ik_error_at_grasp_m": 0.03,
             "max_lift_m": 0.0, "start_m": CANS[1], "desk_edge": "y+"},
        ],
        "clutter_contacts": {"fingertips~bottle@B": {"t": 0.3, "while_can": 1, "phase": "descend"}},
        "checks": [{"criterion": "can_1 in bin", "passed": False, "detail": "unreachable"}],
    }
    summary = {"scene_asset": "desk-eval/test-desk", "scene_version": "sha-x", "invocation_id": "inv123",
               "runs": [{"run_id": "run0000abcdef", "outcome": "failed", "seed": 1, "results": results}]}
    (inv / "summary.json").write_text(json.dumps(summary))
    return inv


def test_export_writes_a_readable_mission_with_diagnosis(tmp_path):
    (mission,) = export_invocation(_run(tmp_path), tmp_path / "missions", video_hz=10)
    assert mission.folder.name == "test-desk-run0000a"
    meta = json.loads((mission.folder / "metadata.json").read_text())
    assert meta["outcome"] == "failed" and meta["cans_cleared"] == 1 and meta["failure_reasons"] == "unreachable"
    (d,) = meta["diagnosis"]
    assert d["can"] == 1 and d["likely"] == "both"
    kinds = [h["kind"] for h in d["hints"]]
    assert "controller" in kinds and "environment" in kinds
    assert any("descent was blocked" in h["hint"] for h in d["hints"])
    assert d["evidence"]["nearest_clutter"][0]["name"] == "bottle@B"
    assert d["evidence"]["cleared_cans_reference"]["cans"] == [0]

    with mission.mcap.open("rb") as f:
        reader = make_reader(f)
        stats = reader.get_summary().statistics
        topics = {c.topic: stats.channel_message_counts[i] for i, c in reader.get_summary().channels.items()}
        assert topics["/task/state"] == 4 and topics["/tf"] == 8 and topics["/result"] == 1
        assert topics["/camera/review"] == 5  # 15 frames at 30 fps resampled to 10 Hz
        times = [m.log_time for _, _, m in reader.iter_messages(log_time_order=False)]
    assert times == sorted(times)
    assert meta["topics"]["/events"]["messages"] >= 3


def test_passing_run_has_no_diagnosis(tmp_path):
    inv = _run(tmp_path)
    summary = json.loads((inv / "summary.json").read_text())
    results = summary["runs"][0]["results"]
    results["cans"][1].update(in_bin=True, failure_reason="none")
    results.update(cans_cleared=2, clutter_contacts={}, checks=[])
    summary["runs"][0]["outcome"] = "passed"
    (inv / "summary.json").write_text(json.dumps(summary))
    (mission,) = export_invocation(inv, tmp_path / "missions", video_hz=0)
    assert mission.metadata["diagnosis"] == [] and mission.metadata["diagnosis_summary"].startswith("passed")
    assert "/camera/review" not in mission.messages

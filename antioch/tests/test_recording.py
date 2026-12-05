import io
import json
import math

import pytest

from so101.record import MockPair, capture
from so101.recording import KEYS, command_at, dof_indices, from_sim, load_recording, to_sim


def mock_trace(tmp_path):
    path = tmp_path / "mock.jsonl"
    pair = MockPair()
    with path.open("w") as file:
        capture(
            pair,
            pair,
            file,
            seconds=0.5,
            hz=30,
            metadata={"source": "synthetic"},
            clock=pair.clock,
            sleep=pair.sleep,
        )
    return path


def test_recorder_preserves_applied_actions_and_measured_response(tmp_path):
    trace = load_recording(mock_trace(tmp_path))
    assert trace.header["metadata"]["source"] == "synthetic"
    assert len(trace.samples) >= 14
    assert any(s["requested"] != s["command"] for s in trace.samples)
    assert any(s["command"] != s["observation"] for s in trace.samples)
    assert all(s["command_t_s"] < s["observation_t_s"] for s in trace.samples)


def test_replay_holds_previous_command_until_actual_send_time(tmp_path):
    trace = load_recording(mock_trace(tmp_path))
    first = trace.samples[0]
    q, index = command_at(trace, first["command_t_s"] - 0.0001, -1)
    assert index == -1 and q == trace.header["initial_observation"]
    q, index = command_at(trace, first["command_t_s"], index)
    assert index == 0 and q == first["command"]
    q, index = command_at(trace, trace.duration + 1, index)
    assert index == len(trace.samples) - 1 and q == trace.samples[-1]["command"]


@pytest.mark.parametrize("corruption", ["units", "nan", "backwards", "truncated", "error"])
def test_replay_rejects_invalid_acquisition(tmp_path, corruption):
    path = mock_trace(tmp_path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if corruption == "units":
        rows[0]["units"]["joints"] = "normalized"
    elif corruption == "nan":
        rows[1]["command"][KEYS[0]] = float("nan")
    elif corruption == "backwards":
        rows[2]["command_t_s"] = 0
    elif corruption == "truncated":
        rows.pop()
    else:
        rows[-1]["status"] = "error"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(ValueError):
        load_recording(path)


def test_joint_mapping_reorders_names_and_converts_gripper_without_clipping():
    assert dof_indices(["Jaw", "Wrist_Roll", "Wrist_Pitch", "Elbow", "Pitch", "Rotation"]) == [
        5,
        4,
        3,
        2,
        1,
        0,
    ]
    low, high = [-math.pi] * 5 + [0.1], [math.pi] * 5 + [1.1]
    q = dict(zip(KEYS, [30, -45, 90, 0, 10, 50]))
    radians = to_sim(q, low, high)
    assert radians[-1] == pytest.approx(0.6)
    assert from_sim(radians, low, high) == pytest.approx(q)
    q[KEYS[0]] = 190
    with pytest.raises(ValueError, match="outside"):
        to_sim(q, low, high)


def test_serial_failure_keeps_partial_recording_marked_as_error():
    pair = MockPair()
    file = io.StringIO()

    def broken(_):
        raise OSError("serial read failed")

    pair.send_action = broken
    with pytest.raises(OSError):
        capture(
            pair,
            pair,
            file,
            seconds=1,
            hz=30,
            metadata={"source": "synthetic"},
            clock=pair.clock,
            sleep=pair.sleep,
        )
    assert json.loads(file.getvalue().splitlines()[-1])["status"] == "error"

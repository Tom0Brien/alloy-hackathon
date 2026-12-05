"""Explicit joint conventions and a small, validated JSONL recording format."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
KEYS = tuple(f"{joint}.pos" for joint in JOINTS)
UNITS = {"joints": "degrees", "gripper": "0_100"}
FORMAT = "so101-calibration-v1"

# Ported from examples/isaac-sim-6.0.1/so101-teleop/scenario.py.
ALIASES = {
    "shoulder_pan": ("shoulder_pan", "Rotation"),
    "shoulder_lift": ("shoulder_lift", "Pitch"),
    "elbow_flex": ("elbow_flex", "Elbow"),
    "wrist_flex": ("wrist_flex", "Wrist_Pitch"),
    "wrist_roll": ("wrist_roll", "Wrist_Roll"),
    "gripper": ("gripper", "Jaw"),
}


def finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def joint_values(values: dict) -> dict[str, float]:
    result = {key: finite(values[key], key) for key in KEYS}
    if not 0 <= result["gripper.pos"] <= 100:
        raise ValueError("gripper.pos must be between 0 and 100")
    return result


def write_row(file, row: dict) -> None:
    file.write(json.dumps(row, allow_nan=False) + "\n")
    file.flush()


@dataclass
class Recording:
    header: dict
    samples: list[dict]

    @property
    def duration(self) -> float:
        return self.samples[-1]["observation_t_s"]


def load_recording(path: str | Path) -> Recording:
    """Refuse incompatible units, malformed timing, and incomplete/error recordings."""
    with Path(path).open() as file:
        rows = [json.loads(line) for line in file if line.strip()]
    if len(rows) < 3 or any(not isinstance(row, dict) for row in rows):
        raise ValueError("recording requires a header, samples, and an end row")
    header, *samples, end = rows
    if header.get("type") != "header" or header.get("format") != FORMAT:
        raise ValueError("unsupported recording format")
    if header.get("units") != UNITS or header.get("keys") != list(KEYS):
        raise ValueError("recording joint order or units do not match this starter")
    if header.get("metadata", {}).get("source") not in {"physical", "synthetic"}:
        raise ValueError("recording must identify its source as physical or synthetic")
    joint_values(header["initial_observation"])
    if end.get("type") != "end" or end.get("status") not in {"completed", "stopped"}:
        raise ValueError("recording did not finish cleanly; inspect its final row")
    if end.get("samples") != len(samples):
        raise ValueError("recording sample count does not match its end row")
    previous_observation = 0.0
    for sample in samples:
        if sample.get("type") != "sample":
            raise ValueError("unexpected row between header and end")
        command_t = finite(sample["command_t_s"], "command_t_s")
        observation_t = finite(sample["observation_t_s"], "observation_t_s")
        if not previous_observation < command_t <= observation_t:
            raise ValueError("timestamps must follow observation -> command -> observation order")
        joint_values(sample["command"])
        joint_values(sample["observation"])
        previous_observation = observation_t
    return Recording(header, samples)


def command_at(recording: Recording, t: float, index: int) -> tuple[dict, int]:
    """Zero-order hold: never use a command before its recorded send-completion time."""
    while index + 1 < len(recording.samples) and recording.samples[index + 1]["command_t_s"] <= t:
        index += 1
    command = recording.header["initial_observation"] if index < 0 else recording.samples[index]["command"]
    return command, index


def dof_indices(names: list[str]) -> list[int]:
    result = []
    for joint in JOINTS:
        matches = [names.index(name) for name in ALIASES[joint] if name in names]
        if len(matches) != 1:
            raise ValueError(f"no unique simulated DOF for {joint}: {names}")
        result.append(matches[0])
    return result


def to_sim(values: dict, lower: list[float], upper: list[float]) -> list[float]:
    """Angles -> radians; gripper percentage -> USD range. Refuse silent clipping."""
    q = joint_values(values)
    targets = [math.radians(q[key]) for key in KEYS[:-1]]
    targets.append(lower[-1] + q[KEYS[-1]] / 100 * (upper[-1] - lower[-1]))
    for joint, value, lo, hi in zip(JOINTS, targets, lower, upper, strict=True):
        if not math.isfinite(lo) or not math.isfinite(hi) or lo >= hi:
            raise ValueError(f"invalid simulated limits for {joint}")
        if not lo <= value <= hi:
            raise ValueError(f"{joint} target {value} rad outside [{lo}, {hi}]; verify zero/sign mapping")
    return targets


def from_sim(values: list[float], lower: list[float], upper: list[float]) -> dict[str, float]:
    """State in hardware units. Do not clip measured gripper overshoot."""
    q = [math.degrees(value) for value in values[:-1]]
    q.append(100 * (values[-1] - lower[-1]) / (upper[-1] - lower[-1]))
    return dict(zip(KEYS, q, strict=True))

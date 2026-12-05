"""Scene and task specification for the desk-clearing evaluation.

A spec describes a desk, a robot mount, a bin and the cans to clear, in metres, Z up, with the desk
top as the reference surface. Positions are XY on the desk top in the scene frame. The same scene
contract (prims tagged with ``task:role``) is what a scanned desk must provide later.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

# Scene contract shared with sim/clear_desk.py (kept in sync by tests/test_pipeline.py).
ROLE_KEY = "task:role"
ROLE_SUPPORT = "support"
ROLE_TARGET = "target"
ROLE_GOAL = "goal"
ROLE_ROBOT_BASE = "robot_base"
GOAL_MIN_KEY = "task:goal_min"
GOAL_MAX_KEY = "task:goal_max"

FRANKA_REACH_M = 0.85
FRANKA_MIN_REACH_M = 0.25


@dataclass(frozen=True)
class Desk:
    size: tuple[float, float]  # x, y extent of the top
    height: float  # top surface above the floor


@dataclass(frozen=True)
class Mount:
    """Robot pedestal standing on the floor beside the desk; the robot base sits on its top."""

    position: tuple[float, float]
    height: float | None = None  # pedestal top above the floor; defaults to the desk height
    pedestal_size: float = 0.25  # square footprint side

    def top(self, desk: Desk) -> float:
        return desk.height if self.height is None else self.height


@dataclass(frozen=True)
class Bin:
    center: tuple[float, float]
    inner_size: tuple[float, float]
    wall_height: float = 0.12
    wall_thickness: float = 0.008
    flare_deg: float = 6.0  # walls lean outward, so the opening is wider than the floor

    def outer_half_extent(self) -> tuple[float, float]:
        """Half footprint at the rim, including wall thickness and flare."""
        grow = self.wall_thickness + self.wall_height * math.tan(math.radians(self.flare_deg))
        return self.inner_size[0] / 2 + grow, self.inner_size[1] / 2 + grow


@dataclass(frozen=True)
class Can:
    position: tuple[float, float]
    radius: float = 0.0265
    height: float = 0.135
    mass: float = 0.015


@dataclass(frozen=True)
class SceneSpec:
    name: str
    desk: Desk
    mount: Mount
    bin: Bin
    cans: tuple[Can, ...] = field(default_factory=tuple)

    def validate(self) -> None:
        """Raise ValueError when the layout cannot be a fair test of the task."""
        if not self.name or "/" in self.name:
            raise ValueError("name must be a non-empty single path segment")
        positives = [*self.desk.size, self.desk.height, *self.bin.inner_size, self.bin.wall_height]
        positives += [self.bin.wall_thickness, self.mount.pedestal_size, self.mount.top(self.desk)]
        for can in self.cans:
            positives += [can.radius, can.height, can.mass]
        if any(value <= 0 for value in positives):
            raise ValueError("all sizes, heights and masses must be positive")
        if not self.cans:
            raise ValueError("at least one can is required")
        half_x, half_y = self.desk.size[0] / 2, self.desk.size[1] / 2
        bin_half = self.bin.outer_half_extent()
        if not 0 <= self.bin.flare_deg < 30:
            raise ValueError("bin flare must be between 0 and 30 degrees")
        ped = self.mount.pedestal_size / 2
        gap = max(abs(self.mount.position[0]) - half_x, abs(self.mount.position[1]) - half_y) - ped
        if gap < 0:
            raise ValueError("robot pedestal must stand off the desk, not overlap it")
        if gap > 0.2:
            raise ValueError("robot pedestal must be within 0.2 m of the desk edge")
        if not _inside(self.bin.center, half_x - bin_half[0], half_y - bin_half[1], 0.0):
            raise ValueError("bin must sit fully on the desk top")
        if _distance(self.bin.center, self.mount.position) > FRANKA_REACH_M:
            raise ValueError("bin is beyond the robot's reach")
        for i, can in enumerate(self.cans):
            if not _inside(can.position, half_x, half_y, can.radius):
                raise ValueError(f"can {i} is not fully on the desk top")
            reach = _distance(can.position, self.mount.position)
            if not FRANKA_MIN_REACH_M <= reach <= FRANKA_REACH_M:
                raise ValueError(f"can {i} is {reach:.2f} m from the robot, outside its reach")
            dx = abs(can.position[0] - self.bin.center[0]) - bin_half[0]
            dy = abs(can.position[1] - self.bin.center[1]) - bin_half[1]
            if max(dx, dy) < can.radius:
                raise ValueError(f"can {i} overlaps the bin")
            for j, other in enumerate(self.cans[:i]):
                if _distance(can.position, other.position) < can.radius + other.radius:
                    raise ValueError(f"cans {j} and {i} overlap")


def _inside(point: tuple[float, float], half_x: float, half_y: float, margin: float) -> bool:
    return abs(point[0]) <= half_x - margin and abs(point[1]) <= half_y - margin


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _pair(value: list[float]) -> tuple[float, float]:
    if len(value) != 2:
        raise ValueError(f"expected [x, y], got {value}")
    return float(value[0]), float(value[1])


def load_spec(path: str | Path) -> SceneSpec:
    """Load and validate a scene spec from JSON."""
    data = json.loads(Path(path).read_text())
    spec = SceneSpec(
        name=data["name"],
        desk=Desk(size=_pair(data["desk"]["size"]), height=float(data["desk"]["height"])),
        mount=Mount(
            position=_pair(data["robot_mount"]["position"]),
            height=float(data["robot_mount"]["height"]) if "height" in data["robot_mount"] else None,
            pedestal_size=float(data["robot_mount"].get("pedestal_size", 0.25)),
        ),
        bin=Bin(
            center=_pair(data["bin"]["center"]),
            inner_size=_pair(data["bin"]["inner_size"]),
            wall_height=float(data["bin"].get("wall_height", 0.12)),
            wall_thickness=float(data["bin"].get("wall_thickness", 0.008)),
            flare_deg=float(data["bin"].get("flare_deg", 6.0)),
        ),
        cans=tuple(
            Can(
                position=_pair(can["position"]),
                radius=float(can.get("radius", 0.0265)),
                height=float(can.get("height", 0.135)),
                mass=float(can.get("mass", 0.015)),
            )
            for can in data["cans"]
        ),
    )
    spec.validate()
    return spec

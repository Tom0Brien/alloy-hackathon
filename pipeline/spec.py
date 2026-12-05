"""Scene and task specification for the desk-clearing evaluation.

A spec describes a desk, a robot, a bin and the cans to clear, in metres, Z up, in the scene frame
(desk centred at the origin). Two robots are supported: a Franka on a pedestal beside the desk
(``robot_mount``), or a Ridgeback + Franka mobile manipulator that starts on the floor and carries
each can to a bin that may stand on the floor. The scene contract (prims tagged with ``task:role``)
is what a scanned desk must provide later.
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
ROBOT_TYPE_KEY = "task:robot"
ROLE_CLUTTER = "clutter"  # fixed objects on the desk the arm must avoid (laptop, monitor, mug)
ROLE_OBSTACLE = "obstacle"  # fixed objects on the floor a mobile base must avoid (chair, wall)

ROBOT_FRANKA_PEDESTAL = "franka_pedestal"
ROBOT_RIDGEBACK_FRANKA = "ridgeback_franka"
ROBOT_COMPACT_FRANKA = "compact_franka"  # our simple 0.56 m round base with a Franka on a column
SCENARIO_FOR_ROBOT = {
    ROBOT_FRANKA_PEDESTAL: "clear_desk",
    ROBOT_RIDGEBACK_FRANKA: "clear_desk_mobile",
    ROBOT_COMPACT_FRANKA: "clear_desk_mobile",
}

FRANKA_REACH_M = 0.85
FRANKA_MIN_REACH_M = 0.25
# Mobile robots: footprint radius for clearance checks, and how far in from a desk edge the arm can
# pick when the base is parked against that edge (Ridgeback from sim/mobile_probe.py measurements).
MOBILE_RADIUS_M = {ROBOT_RIDGEBACK_FRANKA: 0.65, ROBOT_COMPACT_FRANKA: 0.35}
MOBILE_EDGE_REACH_M = 0.30
MOBILE_BIN_CLEARANCE_M = 0.25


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
class Robot:
    type: str = ROBOT_FRANKA_PEDESTAL
    start: tuple[float, float, float] = (0.0, 0.0, 0.0)  # x, y, yaw (rad) on the floor; mobile robot only


@dataclass(frozen=True)
class Bin:
    center: tuple[float, float]
    inner_size: tuple[float, float]
    wall_height: float = 0.12
    wall_thickness: float = 0.008
    flare_deg: float = 6.0  # walls lean outward, so the opening is wider than the floor
    surface: str = "desk"  # "desk" (on the desk top) or "floor"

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
class Block:
    """An axis-aligned box in the scene frame: clutter on the desk or an obstacle on the floor."""

    name: str
    min: tuple[float, float, float]
    max: tuple[float, float, float]

    def footprint_gap(self, point: tuple[float, float], radius: float = 0.0) -> float:
        """Clearance from a circle of ``radius`` at ``point`` to this box's footprint (negative if overlapping)."""
        dx = max(self.min[0] - point[0], 0.0, point[0] - self.max[0])
        dy = max(self.min[1] - point[1], 0.0, point[1] - self.max[1])
        if dx == 0.0 and dy == 0.0:
            return -radius - min(point[0] - self.min[0], self.max[0] - point[0], point[1] - self.min[1], self.max[1] - point[1])
        return math.hypot(dx, dy) - radius

    def rect_gap(self, center: tuple[float, float], half: tuple[float, float]) -> float:
        c = ((self.min[0] + self.max[0]) / 2, (self.min[1] + self.max[1]) / 2)
        h = ((self.max[0] - self.min[0]) / 2, (self.max[1] - self.min[1]) / 2)
        return _rect_gap(center, half, c, h)


@dataclass(frozen=True)
class SceneSpec:
    name: str
    desk: Desk
    mount: Mount | None
    bin: Bin
    cans: tuple[Can, ...] = field(default_factory=tuple)
    robot: Robot = field(default_factory=Robot)
    clutter: tuple[Block, ...] = field(default_factory=tuple)
    obstacles: tuple[Block, ...] = field(default_factory=tuple)

    @property
    def mobile(self) -> bool:
        return self.robot.type in MOBILE_RADIUS_M

    @property
    def scenario(self) -> str:
        return SCENARIO_FOR_ROBOT[self.robot.type]

    def validate(self) -> None:
        """Raise ValueError when the layout cannot be a fair test of the task."""
        if not self.name or "/" in self.name:
            raise ValueError("name must be a non-empty single path segment")
        if self.robot.type not in SCENARIO_FOR_ROBOT:
            raise ValueError(f"unknown robot type {self.robot.type!r}")
        if self.bin.surface not in ("desk", "floor"):
            raise ValueError("bin surface must be 'desk' or 'floor'")
        positives = [*self.desk.size, self.desk.height, *self.bin.inner_size, self.bin.wall_height]
        positives += [self.bin.wall_thickness]
        if self.mount is not None:
            positives += [self.mount.pedestal_size, self.mount.top(self.desk)]
        for can in self.cans:
            positives += [can.radius, can.height, can.mass]
        if any(value <= 0 for value in positives):
            raise ValueError("all sizes, heights and masses must be positive")
        if not self.cans:
            raise ValueError("at least one can is required")
        if not 0 <= self.bin.flare_deg < 30:
            raise ValueError("bin flare must be between 0 and 30 degrees")
        half_x, half_y = self.desk.size[0] / 2, self.desk.size[1] / 2
        bin_half = self.bin.outer_half_extent()
        if self.bin.surface == "desk":
            if not _inside(self.bin.center, half_x - bin_half[0], half_y - bin_half[1], 0.0):
                raise ValueError("bin must sit fully on the desk top")
        elif _rect_gap(self.bin.center, bin_half, (0.0, 0.0), (half_x, half_y)) < MOBILE_BIN_CLEARANCE_M:
            raise ValueError(f"floor bin must stand at least {MOBILE_BIN_CLEARANCE_M} m clear of the desk")
        for i, can in enumerate(self.cans):
            if not _inside(can.position, half_x, half_y, can.radius):
                raise ValueError(f"can {i} is not fully on the desk top")
            if self.bin.surface == "desk":
                dx = abs(can.position[0] - self.bin.center[0]) - bin_half[0]
                dy = abs(can.position[1] - self.bin.center[1]) - bin_half[1]
                if max(dx, dy) < can.radius:
                    raise ValueError(f"can {i} overlaps the bin")
            for j, other in enumerate(self.cans[:i]):
                if _distance(can.position, other.position) < can.radius + other.radius:
                    raise ValueError(f"cans {j} and {i} overlap")
            for block in self.clutter:
                if block.footprint_gap(can.position, can.radius) < 0:
                    raise ValueError(f"can {i} overlaps clutter {block.name!r}")
        for block in (*self.clutter, *self.obstacles):
            if any(block.max[k] <= block.min[k] for k in range(3)):
                raise ValueError(f"block {block.name!r} has a non-positive size")
        if self.bin.surface == "desk":
            for block in self.clutter:
                if block.rect_gap(self.bin.center, bin_half) < 0:
                    raise ValueError(f"bin overlaps clutter {block.name!r}")
        elif any(block.rect_gap(self.bin.center, bin_half) < MOBILE_BIN_CLEARANCE_M for block in self.obstacles):
            raise ValueError(f"floor bin must stand at least {MOBILE_BIN_CLEARANCE_M} m clear of obstacles")
        if self.mobile:
            self._validate_mobile(half_x, half_y, bin_half)
        else:
            self._validate_pedestal(half_x, half_y)

    def _validate_pedestal(self, half_x: float, half_y: float) -> None:
        if self.mount is None:
            raise ValueError("a pedestal Franka needs robot_mount")
        if self.bin.surface != "desk":
            raise ValueError("a pedestal Franka can only reach a bin on the desk")
        ped = self.mount.pedestal_size / 2
        gap = max(abs(self.mount.position[0]) - half_x, abs(self.mount.position[1]) - half_y) - ped
        if gap < 0:
            raise ValueError("robot pedestal must stand off the desk, not overlap it")
        if gap > 0.2:
            raise ValueError("robot pedestal must be within 0.2 m of the desk edge")
        if _distance(self.bin.center, self.mount.position) > FRANKA_REACH_M:
            raise ValueError("bin is beyond the robot's reach")
        for i, can in enumerate(self.cans):
            reach = _distance(can.position, self.mount.position)
            if not FRANKA_MIN_REACH_M <= reach <= FRANKA_REACH_M:
                raise ValueError(f"can {i} is {reach:.2f} m from the robot, outside its reach")

    def _validate_mobile(self, half_x: float, half_y: float, bin_half: tuple[float, float]) -> None:
        start = self.robot.start[:2]
        radius = MOBILE_RADIUS_M[self.robot.type]
        if _rect_gap(start, (0.0, 0.0), (0.0, 0.0), (half_x, half_y)) < radius:
            raise ValueError("mobile robot must start clear of the desk")
        if self.bin.surface == "floor" and _rect_gap(start, (0.0, 0.0), self.bin.center, bin_half) < radius:
            raise ValueError("mobile robot must start clear of the bin")
        for block in self.obstacles:
            if block.footprint_gap(start, radius) < 0:
                raise ValueError(f"mobile robot must start clear of obstacle {block.name!r}")
        for i, can in enumerate(self.cans):
            edge = min(half_x - abs(can.position[0]), half_y - abs(can.position[1]))
            if edge > MOBILE_EDGE_REACH_M:
                raise ValueError(f"can {i} is {edge:.2f} m in from the nearest desk edge, outside the arm's reach")

def _inside(point: tuple[float, float], half_x: float, half_y: float, margin: float) -> bool:
    return abs(point[0]) <= half_x - margin and abs(point[1]) <= half_y - margin


def _rect_gap(c1, h1, c2, h2) -> float:
    """Clearance between two axis-aligned rectangles given centres and half extents (negative if overlapping)."""
    gx = abs(c1[0] - c2[0]) - h1[0] - h2[0]
    gy = abs(c1[1] - c2[1]) - h1[1] - h2[1]
    if gx > 0 and gy > 0:
        return math.hypot(gx, gy)
    return max(gx, gy)


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _pair(value: list[float]) -> tuple[float, float]:
    if len(value) != 2:
        raise ValueError(f"expected [x, y], got {value}")
    return float(value[0]), float(value[1])


def _mount(data: dict | None) -> Mount | None:
    if data is None:
        return None
    return Mount(
        position=_pair(data["position"]),
        height=float(data["height"]) if "height" in data else None,
        pedestal_size=float(data.get("pedestal_size", 0.25)),
    )


def _robot(data: dict | None) -> Robot:
    if data is None:
        return Robot()
    start = data.get("start", [0.0, 0.0, 0.0])
    if len(start) != 3:
        raise ValueError(f"robot start must be [x, y, yaw], got {start}")
    return Robot(type=data.get("type", ROBOT_FRANKA_PEDESTAL), start=tuple(float(v) for v in start))


def _blocks(items: list[dict] | None) -> tuple[Block, ...]:
    blocks = []
    for i, item in enumerate(items or []):
        lo, hi = item["min"], item["max"]
        if len(lo) != 3 or len(hi) != 3:
            raise ValueError(f"block {i}: min and max must be [x, y, z]")
        blocks.append(Block(item.get("name", f"block_{i}"), tuple(map(float, lo)), tuple(map(float, hi))))
    return tuple(blocks)


def spec_from_dict(data: dict) -> SceneSpec:
    """Build and validate a spec from the JSON structure used by ``specs/*.json``."""
    spec = SceneSpec(
        name=data["name"],
        desk=Desk(size=_pair(data["desk"]["size"]), height=float(data["desk"]["height"])),
        mount=_mount(data.get("robot_mount")),
        robot=_robot(data.get("robot")),
        bin=Bin(
            center=_pair(data["bin"]["center"]),
            inner_size=_pair(data["bin"]["inner_size"]),
            wall_height=float(data["bin"].get("wall_height", 0.12)),
            wall_thickness=float(data["bin"].get("wall_thickness", 0.008)),
            flare_deg=float(data["bin"].get("flare_deg", 6.0)),
            surface=data["bin"].get("surface", "desk"),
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
        clutter=_blocks(data.get("clutter")),
        obstacles=_blocks(data.get("obstacles")),
    )
    spec.validate()
    return spec


def load_spec(path: str | Path) -> SceneSpec:
    """Load and validate a scene spec from JSON."""
    return spec_from_dict(json.loads(Path(path).read_text()))


def spec_to_dict(spec: SceneSpec) -> dict:
    """The inverse of ``spec_from_dict`` (used by ingest to write the spec it derived)."""
    data: dict = {
        "name": spec.name,
        "desk": {"size": list(spec.desk.size), "height": spec.desk.height},
        "bin": {
            "surface": spec.bin.surface,
            "center": list(spec.bin.center),
            "inner_size": list(spec.bin.inner_size),
            "wall_height": spec.bin.wall_height,
            "wall_thickness": spec.bin.wall_thickness,
            "flare_deg": spec.bin.flare_deg,
        },
        "cans": [
            {"position": list(c.position), "radius": c.radius, "height": c.height, "mass": c.mass} for c in spec.cans
        ],
        "clutter": [{"name": b.name, "min": list(b.min), "max": list(b.max)} for b in spec.clutter],
        "obstacles": [{"name": b.name, "min": list(b.min), "max": list(b.max)} for b in spec.obstacles],
    }
    if spec.mobile:
        data["robot"] = {"type": spec.robot.type, "start": list(spec.robot.start)}
    else:
        data["robot_mount"] = {"position": list(spec.mount.position), "pedestal_size": spec.mount.pedestal_size}
        if spec.mount.height is not None:
            data["robot_mount"]["height"] = spec.mount.height
    return data

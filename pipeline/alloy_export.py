"""Antioch evaluation runs → Alloy missions (one ``.mcap`` plus a ``metadata.json`` sidecar per run).

    uv run python -m pipeline alloy outputs/<invocation_id> [--out alloy_missions] [--video-hz 10] [--upload]

Each run becomes the folder ``<out>/<scene>-<run_id[:8]>/``, which uploads to Alloy as one mission:

``run.mcap`` (JSON-encoded messages under Foxglove's well-known schema names, so Foxglove and Alloy show them
without a plugin):

- ``/tf`` (foxglove.FrameTransform): ``world → base`` (x, y, yaw) and ``world → hand``, at 10 Hz
- ``/scene`` (foxglove.SceneUpdate): the desk top, clutter boxes, the bin's success volume and the cans, as
  they move
- ``/task/state`` (desk_eval.TaskState): phase, current can, base, hand and can positions, hand–can distance;
  one flat message per sample, so it plots directly
- ``/events`` (foxglove.Log): phase changes, clutter contacts (proxy), the outcome of each can, failed checks
- ``/result`` (desk_eval.RunResult): the run's full result record, once at the end
- ``/diagnosis`` (desk_eval.Diagnosis): the diagnosis below, once at the end
- ``/diagnostics`` (diagnostic_msgs/msg/DiagnosticArray, as JSON): controller phase changes, clutter contacts,
  and every can and check at the end; Alloy's Inspect > Diagnostics shows it

Message times are the run's approximate wall-clock start (from its log) plus simulation seconds.
- ``/camera/review`` (foxglove.CompressedImage): JPEG frames from the review camera, resampled to ``--video-hz``

The Foxglove schemas are the official ones (``pipeline/foxglove_schemas``), embedded in the file.

``metadata.json``: Alloy's sidecar, flat scalar keys only (Alloy turns them into mission filters): scene,
robot, outcome, failures, ``likely_cause`` and a one-line ``diagnosis_summary``.

``diagnosis.json`` (also on ``/diagnosis``): per failed can, the measured evidence (reach, grasp IK error, lift, nearby
clutter, contacts) and hints that separate "the scene is hard" from "the controller fell short". The hints
are evidence for the agent to weigh, not verdicts; a counterfactual run (move the clutter or the can) is what
settles it.
"""

from __future__ import annotations

import base64
import json
import math
import subprocess
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

FRANKA_REACH_M = 0.855
NOMINAL_CAN_RADIUS_M = 0.0265  # the trajectory does not record radii; only used for drawing
IK_ERROR_LIMIT_M = 0.01  # a grasp pose missed by more than this cannot close on a slim can
CLUTTER_NEAR_M = 0.05

_LOG_LEVEL = {"debug": 1, "info": 2, "warning": 3, "error": 4}

FOXGLOVE_SCHEMAS = Path(__file__).with_name("foxglove_schemas")  # official @foxglove/schemas JSON schemas

SCHEMAS: dict[str, dict] = {
    **{f"foxglove.{n}": json.loads((FOXGLOVE_SCHEMAS / f"{n}.json").read_text())
       for n in ("FrameTransform", "SceneUpdate", "Log", "CompressedImage")},
    "desk_eval.TaskState": {
        "type": "object",
        "description": "Controller phase and measured positions (m, world frame) at one sample",
        "properties": {
            "t": {"type": "number"},
            "phase": {"type": "string"},
            "can": {"type": "integer", "description": "can being worked on, -1 when none"},
            "base": {"type": "object"},
            "hand": {"type": "object"},
            "cans": {"type": "array"},
            "hand_to_can_m": {"type": ["number", "null"]},
            "base_to_can_m": {"type": ["number", "null"]},
        },
    },
    "desk_eval.RunResult": {
        "type": "object",
        "description": "Run totals and the full Antioch result as JSON",
        "properties": {
            "cans_cleared": {"type": "integer"},
            "cans_total": {"type": "integer"},
            "sim_seconds": {"type": "number"},
            "result_json": {"type": "string"},
        },
    },
    "diagnostic_msgs/msg/DiagnosticArray": {
        "type": "object",
        "description": "ROS 2 diagnostic_msgs/DiagnosticArray as JSON: controller phase, can and check status",
        "properties": {
            "header": {"type": "object", "properties": {
                "stamp": {"type": "object", "properties": {"sec": {"type": "integer"}, "nanosec": {"type": "integer"}}},
                "frame_id": {"type": "string"}}},
            "status": {"type": "array", "items": {"type": "object", "properties": {
                "level": {"type": "integer", "description": "0 OK, 1 WARN, 2 ERROR, 3 STALE"},
                "name": {"type": "string"}, "message": {"type": "string"}, "hardware_id": {"type": "string"},
                "values": {"type": "array", "items": {"type": "object", "properties": {
                    "key": {"type": "string"}, "value": {"type": "string"}}}}}}},
        },
    },
    "desk_eval.Diagnosis": {
        "type": "object",
        "description": "Per failed can: measured evidence, controller/environment hints and counterfactual runs",
        "properties": {"summary": {"type": "string"}, "cans": {"type": "array"}},
    },
}


_ORIGIN_NS = 0  # wall-clock time of sim t = 0 for the run being exported (set by export_run)


def _run_origin_ns(run_dir: Path, results: dict) -> int:
    """Approximate wall-clock start of the run: the log's last timestamp minus the run's wall seconds.

    Message times are then that start plus simulation seconds, so missions sort by when they ran while
    the timeline keeps sim time (the run is slower than real time).
    """
    import re
    from datetime import UTC, datetime

    wall = float(results.get("wall_seconds") or 0.0)
    end = None
    log = run_dir / "output.log"
    if log.exists():
        stamps = re.findall(r"^(20\d\d-\d\d-\d\dT\d\d:\d\d:\d\dZ) \[", log.read_text(errors="replace"), re.MULTILINE)
        if stamps:
            end = datetime.strptime(stamps[-1], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).timestamp()
    if end is None:
        traj = run_dir / "trajectory.json"
        end = traj.stat().st_mtime if traj.exists() else wall
    return round((end - wall) * 1e9)


def _stamp(t: float) -> dict:
    sec, nsec = divmod(_ns(t), 1_000_000_000)
    return {"sec": sec, "nsec": nsec}


def _ns(t: float) -> int:
    return _ORIGIN_NS + round(t * 1e9)


def _yaw_quat(yaw: float) -> dict:
    return {"x": 0.0, "y": 0.0, "z": math.sin(yaw / 2), "w": math.cos(yaw / 2)}


def _xyz(p) -> dict:
    return {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])}


def _box_gap_xy(point, lo, hi) -> float:
    """Horizontal distance from a point to an axis-aligned box footprint (0 inside)."""
    dx = max(lo[0] - point[0], 0.0, point[0] - hi[0])
    dy = max(lo[1] - point[1], 0.0, point[1] - hi[1])
    return math.hypot(dx, dy)


@dataclass
class Event:
    t: float
    level: str
    name: str
    message: str


@dataclass
class Mission:
    folder: Path
    mcap: Path
    metadata: dict
    messages: dict[str, int] = field(default_factory=dict)
    diagnosis: list[dict] = field(default_factory=list)


# --------------------------------------------------------------------------------------------- diagnosis


def diagnose(results: dict, task: dict, samples: list[dict]) -> list[dict]:
    """Measured evidence and hints for every can that did not reach the bin."""
    clutter = task.get("clutter", [])
    contacts = results.get("clutter_contacts") or {}

    def grasp_metrics(i: int) -> dict:
        w = [s for s in samples if s["can"] == i and s["phase"] in ("descend", "close")]
        if not w:
            return {}
        return {
            "hand_to_can_m": round(min(math.dist(s["hand"], s["cans"][i]) for s in w), 4),
            "hand_to_can_xy_m": round(min(math.dist(s["hand"][:2], s["cans"][i][:2]) for s in w), 4),
            "base_to_can_m": round(min(math.dist(s["base"][:2], s["cans"][i][:2]) for s in w), 3),
        }

    cleared = [c for c in results.get("cans", []) if c.get("in_bin")]
    reference = {}
    if cleared:
        per = [grasp_metrics(c["can"]) for c in cleared]
        per = [p for p in per if p]
        iks = [c["ik_error_at_grasp_m"] for c in cleared if c.get("ik_error_at_grasp_m") is not None]
        if per:
            reference = {k: round(max(p[k] for p in per), 4) for k in per[0]}
        if iks:
            reference["ik_error_at_grasp_m"] = max(iks)
        reference["cans"] = [c["can"] for c in cleared]
    out = []
    for record in results.get("cans", []):
        if record.get("in_bin"):
            continue
        i = record["can"]
        start = record.get("start_m") or [math.nan] * 3
        height = (task.get("target_heights") or [0.13] * (i + 1))[i]
        working = [s for s in samples if s["can"] == i]
        reach = [math.dist(s["base"][:2], s["cans"][i][:2]) for s in working if s["phase"] in ("descend", "close")]
        hand_gap = [math.dist(s["hand"], s["cans"][i]) for s in working]
        near = sorted(
            (
                {
                    "name": box["name"],
                    "gap_m": round(max(_box_gap_xy(start, box["min"], box["max"]) - NOMINAL_CAN_RADIUS_M, 0.0), 3),
                    "taller_than_can_m": round(box["max"][2] - (task["support_top_z"] + height), 3),
                }
                for box in clutter
            ),
            key=lambda c: c["gap_m"],
        )[:3]
        can_contacts = [{"pair": k, **v} for k, v in contacts.items() if v.get("while_can") == i]
        phases = sorted({s["phase"] for s in working}, key=[s["phase"] for s in working].index)
        ik = record.get("ik_error_at_grasp_m")
        hints = []
        grasp = grasp_metrics(i)
        if ik is not None and ik > IK_ERROR_LIMIT_M:
            ref = reference.get("ik_error_at_grasp_m")
            hints.append({
                "kind": "controller",
                "hint": f"the arm missed the commanded grasp pose by {ik * 100:.1f} cm (limit {IK_ERROR_LIMIT_M * 100:.0f} cm"
                        + (f"; at most {ref * 100:.1f} cm on the cans it cleared" if ref is not None else "") + ")",
            })
        if (grasp and "hand_to_can_xy_m" in reference and grasp["hand_to_can_xy_m"] <= reference["hand_to_can_xy_m"] + 0.005
                and ik is not None and ik > IK_ERROR_LIMIT_M):
            hints.append({
                "kind": "controller",
                "hint": f"the hand lined up over the can as well as on the cleared cans ({grasp['hand_to_can_xy_m'] * 100:.1f} cm "
                        "horizontal) but did not get down to the grasp pose: the descent was blocked, not mis-aimed. "
                        "Rotating the grasp about z so the fingers close away from the nearest clutter may clear it",
            })
        if reach and min(reach) > FRANKA_REACH_M - 0.15:
            hints.append({
                "kind": "controller",
                "hint": f"the base parked {min(reach):.2f} m from the can, near the arm's {FRANKA_REACH_M} m reach; "
                        "a closer or different base pose may reach it",
            })
        if can_contacts:
            hints.append({
                "kind": "environment",
                "hint": "the hand touched clutter while working on this can: "
                        + ", ".join(f"{c['pair']} at t={c['t']} s ({c['phase']})" for c in can_contacts),
            })
        crowded = [c for c in near if c["gap_m"] < CLUTTER_NEAR_M and c["taller_than_can_m"] > 0]
        if crowded:
            hints.append({
                "kind": "environment",
                "hint": "taller clutter within "
                        f"{CLUTTER_NEAR_M * 100:.0f} cm of the can: "
                        + ", ".join(f"{c['name']} ({c['gap_m'] * 100:.1f} cm away, {c['taller_than_can_m'] * 100:.0f} cm taller)"
                                    for c in crowded),
            })
        if record.get("desk_edge"):
            hints.append({"kind": "environment", "hint": f"the can is near the desk's {record['desk_edge']} edge"})
        kinds = {h["kind"] for h in hints}
        out.append({
            "can": i,
            "failure_reason": record.get("failure_reason"),
            "phases_reached": phases,
            "evidence": {
                "start_m": start,
                "final_m": record.get("final_m"),
                "max_lift_m": record.get("max_lift_m"),
                "ik_error_at_grasp_m": ik,
                "tilt_at_grasp_deg": record.get("tilt_at_grasp_deg"),
                "closest_base_to_can_m": round(min(reach), 3) if reach else None,
                "closest_hand_to_can_m": round(min(hand_gap), 3) if hand_gap else None,
                "grasp": grasp,
                "cleared_cans_reference": reference,
                "nearest_clutter": near,
                "clutter_contacts": can_contacts,
            },
            "hints": hints,
            "likely": "both" if kinds == {"controller", "environment"} else (kinds.pop() if kinds else "unknown"),
            "counterfactuals": [
                f"environment: move {near[0]['name']} {CLUTTER_NEAR_M * 200:.0f} cm away from can {i}" if near else None,
                f"environment: move can {i} 10 cm toward the desk centre",
                f"controller: same scene, grasp can {i} with the gripper rotated 90 degrees about z" if near else None,
            ],
        })
    for d in out:
        d["counterfactuals"] = [c for c in d["counterfactuals"] if c]
    return out


def _summary_line(diagnosis: list[dict], results: dict) -> str:
    cleared, total = results.get("cans_cleared"), results.get("cans_total")
    if not diagnosis:
        return f"passed: {cleared}/{total} cans cleared"
    parts = [f"can {d['can']} {d['failure_reason']} (likely {d['likely']}: "
             + "; ".join(h["hint"] for h in d["hints"][:2]) + ")" for d in diagnosis]
    return f"{cleared}/{total} cans cleared. " + " ".join(parts)


# --------------------------------------------------------------------------------------------- events


def _events(results: dict, samples: list[dict], end_t: float) -> list[Event]:
    events, last = [], None
    for s in samples:
        key = (s["phase"], s["can"])
        if key != last:
            label = f"can {s['can']}: {s['phase']}" if s["can"] >= 0 else s["phase"]
            events.append(Event(s["t"], "debug", "controller.phase", label))
            last = key
    for pair, c in (results.get("clutter_contacts") or {}).items():
        events.append(Event(c["t"], "warning", "contact.proxy",
                            f"clutter contact (proxy) {pair} while can {c.get('while_can')} {c.get('phase')}"))
    for record in results.get("cans", []):
        ok = record.get("in_bin")
        msg = f"can {record['can']}: {'in bin' if ok else record.get('failure_reason')}"
        if not ok:
            msg += f" (ik_error_at_grasp {record.get('ik_error_at_grasp_m')} m, max_lift {record.get('max_lift_m')} m)"
        events.append(Event(end_t, "info" if ok else "error", "result.can", msg))
    for check in results.get("checks", []):
        if not check.get("passed"):
            detail = str(check.get("detail"))
            events.append(Event(end_t, "error", "result.check", f"FAILED {check['criterion']}: {detail[:300]}"))
    return sorted(events, key=lambda e: e.t)


# --------------------------------------------------------------------------------------------- result


def _drop_empty(value):
    """Remove None values and empty lists/dicts, recursively.

    A field that is null in every message gets Arrow's null type, which Alloy's tables cannot store, and
    the whole topic then fails to query ("Hosted SQL did not return a complete Arrow result").
    """
    if isinstance(value, dict):
        out = {k: _drop_empty(v) for k, v in value.items()}
        return {k: v for k, v in out.items() if v is not None and v != [] and v != {}}
    if isinstance(value, list):
        return [_drop_empty(v) for v in value if v is not None]
    return value


def _queryable_result(results: dict) -> dict:
    """The result record reshaped for table-style querying in Alloy Storage.

    Alloy's agent could not query the raw record: its clutter contacts are keyed by names such as
    ``fingertips~bottle@Object_6`` and its first check carries the whole task layout as a JSON string. Here
    keys are fixed identifiers, contacts are a list of records, check details are short strings, and fields
    with no value are left out.
    """
    out = {k: v for k, v in results.items() if k not in ("cans", "checks", "clutter_contacts")}
    out["cans"] = results.get("cans", [])
    out["checks"] = [{"criterion": c.get("criterion"), "passed": bool(c.get("passed")),
                      "detail": str(c.get("detail"))[:300]} for c in results.get("checks", [])]
    out["clutter_contacts"] = [{"pair": pair, "t": c.get("t"), "while_can": c.get("while_can"), "phase": c.get("phase")}
                               for pair, c in (results.get("clutter_contacts") or {}).items()]
    record = _drop_empty(out)
    record["result_json"] = json.dumps(results, separators=(",", ":"))
    return record


# --------------------------------------------------------------------------------------------- diagnostics


def _diag(t: float, statuses: list[dict]) -> tuple[float, dict]:
    sec, nsec = divmod(_ns(t), 1_000_000_000)
    return t, {"header": {"stamp": {"sec": sec, "nanosec": nsec}, "frame_id": ""}, "status": statuses}


def _status(level: int, name: str, message: str, **values) -> dict:
    return {"level": level, "name": name, "message": message, "hardware_id": "compact_franka",
            "values": [{"key": k, "value": str(v)} for k, v in values.items()]}


def _diagnostics(results: dict, samples: list[dict], diagnosis: list[dict], end_t: float):
    """ROS-style status, which Alloy's Inspect > Diagnostics shows: the controller's phase at each change,
    a warning at each clutter contact, and every can and check at the end."""
    out, last = [], None
    for s in samples:
        if (s["phase"], s["can"]) != last:
            last = (s["phase"], s["can"])
            out.append(_diag(s["t"], [_status(0, "controller", f"can {s['can']}: {s['phase']}" if s["can"] >= 0
                                              else s["phase"], phase=s["phase"], can=s["can"])]))
    for pair, c in (results.get("clutter_contacts") or {}).items():
        out.append(_diag(c["t"], [_status(1, "clutter contact (proxy)", pair, while_can=c.get("while_can"),
                                          phase=c.get("phase"))]))
    by_can = {d["can"]: d for d in diagnosis}
    final = []
    for record in results.get("cans", []):
        i = record["can"]
        if record.get("in_bin"):
            final.append(_status(0, f"can {i}", "in bin", ik_error_at_grasp_m=record.get("ik_error_at_grasp_m")))
        else:
            d = by_can.get(i, {})
            final.append(_status(2, f"can {i}", f"{record.get('failure_reason')} (likely {d.get('likely', 'unknown')})",
                                 ik_error_at_grasp_m=record.get("ik_error_at_grasp_m"),
                                 max_lift_m=record.get("max_lift_m"),
                                 **{f"hint_{k}": h["hint"] for k, h in enumerate(d.get("hints", []))}))
    for check in results.get("checks", []):
        final.append(_status(0 if check.get("passed") else 2, f"check: {check['criterion']}",
                             "passed" if check.get("passed") else str(check.get("detail"))[:200]))
    out.append(_diag(end_t, final))
    return out


# --------------------------------------------------------------------------------------------- scene


def _cube(entity_id, t, centre, size, rgba, metadata=None) -> dict:
    return _entity(entity_id, t, cubes=[{
        "pose": {"position": _xyz(centre), "orientation": _yaw_quat(0)},
        "size": _xyz(size),
        "color": dict(zip("rgba", rgba, strict=True)),
    }], metadata=metadata)


def _entity(entity_id, t, cubes=(), cylinders=(), metadata=None) -> dict:
    return {
        "timestamp": _stamp(t), "frame_id": "world", "id": entity_id,
        "lifetime": {"sec": 0, "nsec": 0}, "frame_locked": False,
        "metadata": [{"key": k, "value": str(v)} for k, v in (metadata or {}).items()],
        "arrows": [], "cubes": list(cubes), "spheres": [], "cylinders": list(cylinders),
        "lines": [], "triangles": [], "texts": [], "models": [],
    }


def _static_scene(task: dict, t: float) -> dict:
    top = task["support_top_z"]
    lo, hi = task["support_min_xy"], task["support_max_xy"]
    entities = [_cube("desk", t, [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, top - 0.015],
                      [hi[0] - lo[0], hi[1] - lo[1], 0.03], (0.55, 0.55, 0.58, 1.0), {"role": "support"})]
    g0, g1 = task["goal_min"], task["goal_max"]
    entities.append(_cube("bin", t, [(a + b) / 2 for a, b in zip(g0, g1, strict=True)],
                          [b - a for a, b in zip(g0, g1, strict=True)], (0.2, 0.7, 0.45, 0.35), {"role": "goal"}))
    for box in task.get("clutter", []):
        entities.append(_cube(f"clutter/{box['name']}", t,
                              [(a + b) / 2 for a, b in zip(box["min"], box["max"], strict=True)],
                              [b - a for a, b in zip(box["min"], box["max"], strict=True)],
                              (0.85, 0.55, 0.2, 0.6), {"role": "clutter", "name": box["name"]}))
    for o in task.get("obstacles", []):
        if "min" in o and "max" in o:
            entities.append(_cube(f"obstacle/{o.get('name', '')}", t,
                                  [(a + b) / 2 for a, b in zip(o["min"], o["max"], strict=True)],
                                  [b - a for a, b in zip(o["min"], o["max"], strict=True)],
                                  (0.6, 0.2, 0.2, 0.6), {"role": "obstacle"}))
    return {"deletions": [], "entities": entities}


def _cans_scene(task: dict, sample: dict, failed: set[int]) -> dict:
    heights = task.get("target_heights") or []
    entities = []
    for i, p in enumerate(sample["cans"]):
        h = heights[i] if i < len(heights) else 0.13
        colour = (0.85, 0.15, 0.15, 1.0) if i in failed else (0.75, 0.78, 0.85, 1.0)
        entities.append(_entity(f"can/{i}", sample["t"], cylinders=[{
            "pose": {"position": _xyz(p), "orientation": _yaw_quat(0)},
            "size": _xyz([2 * NOMINAL_CAN_RADIUS_M, 2 * NOMINAL_CAN_RADIUS_M, h]),
            "bottom_scale": 1.0, "top_scale": 1.0,
            "color": dict(zip("rgba", colour, strict=True)),
        }], metadata={"role": "target", "can": i}))
    return {"deletions": [], "entities": entities}


# --------------------------------------------------------------------------------------------- frames


def _frames(run_dir: Path, end_t: float, hz: float):
    """(t, jpeg bytes) review-camera frames at about ``hz``.

    Frames are taken every other 60 Hz physics step; the first few are skipped while the render product
    warms up, so the sequence is aligned to the run's end.
    """
    archive = run_dir / "video_frames.zip"
    if hz <= 0 or not archive.exists():
        return
    with zipfile.ZipFile(archive) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".jpg"))
        fps = float(z.read("fps.txt").decode().strip()) if "fps.txt" in z.namelist() else 30.0
        if not names:
            return
        step = max(1, round(fps / hz))
        first_t = end_t - (len(names) - 1) / fps
        for k in range(0, len(names), step):
            yield first_t + k / fps, z.read(names[k])


# --------------------------------------------------------------------------------------------- export


def export_run(run_dir: Path, run: dict, invocation: dict, out_root: Path, video_hz: float = 10.0) -> Mission:
    from mcap.writer import CompressionType, Writer

    global _ORIGIN_NS
    results = run.get("results") or {}
    _ORIGIN_NS = _run_origin_ns(run_dir, results)
    trajectory_path = run_dir / "trajectory.json"
    trajectory = json.loads(trajectory_path.read_text()) if trajectory_path.exists() else {"task": {}, "samples": []}
    task, samples = trajectory["task"], trajectory["samples"]
    end_t = float(results.get("sim_seconds") or (samples[-1]["t"] if samples else 0.0))
    diagnosis = diagnose(results, task, samples)
    failed = {d["can"] for d in diagnosis}

    scene = str(invocation.get("scene_asset", "scene")).split("/")[-1]
    folder = out_root / f"{scene}-{run['run_id'][:8]}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "run.mcap"
    counts: dict[str, int] = {}

    with path.open("wb") as stream:
        writer = Writer(stream, compression=CompressionType.LZ4)
        writer.start(profile="", library="desk-eval alloy_export")
        schema_ids = {name: writer.register_schema(name=name, encoding="jsonschema",
                                                   data=json.dumps({**body, "title": name}).encode())
                      for name, body in SCHEMAS.items()}
        topics = {
            "/tf": "foxglove.FrameTransform",
            "/scene": "foxglove.SceneUpdate",
            "/task/state": "desk_eval.TaskState",
            "/events": "foxglove.Log",
            "/result": "desk_eval.RunResult",
            "/diagnosis": "desk_eval.Diagnosis",
            "/diagnostics": "diagnostic_msgs/msg/DiagnosticArray",
            "/camera/review": "foxglove.CompressedImage",
        }
        channels = {topic: writer.register_channel(topic=topic, message_encoding="json", schema_id=schema_ids[s])
                    for topic, s in topics.items()}
        sequence = 0

        def emit(topic: str, t: float, message: dict) -> None:
            nonlocal sequence
            sequence += 1
            counts[topic] = counts.get(topic, 0) + 1
            writer.add_message(channels[topic], log_time=_ns(t), publish_time=_ns(t), sequence=sequence,
                               data=json.dumps(message, separators=(",", ":")).encode())

        messages: list[tuple[float, str, dict]] = [(0.0, "/scene", _static_scene(task, 0.0))] if task else []
        for s in samples:
            t = s["t"]
            bx, by, yaw = s["base"]
            messages.append((t, "/tf", {"timestamp": _stamp(t), "parent_frame_id": "world", "child_frame_id": "base",
                                        "translation": _xyz([bx, by, 0.0]), "rotation": _yaw_quat(yaw)}))
            messages.append((t, "/tf", {"timestamp": _stamp(t), "parent_frame_id": "world", "child_frame_id": "hand",
                                        "translation": _xyz(s["hand"]), "rotation": _yaw_quat(0)}))
            messages.append((t, "/scene", _cans_scene(task, s, failed)))
            current = s["cans"][s["can"]] if 0 <= s["can"] < len(s["cans"]) else None
            messages.append((t, "/task/state", {
                "t": t, "phase": s["phase"], "can": s["can"],
                "base": {"x": bx, "y": by, "yaw": yaw}, "hand": _xyz(s["hand"]),
                "cans": [_xyz(p) for p in s["cans"]],
                "hand_to_can_m": round(math.dist(s["hand"], current), 4) if current else None,
                "base_to_can_m": round(math.dist([bx, by], current[:2]), 4) if current else None,
            }))
        for e in _events(results, samples, end_t):
            messages.append((e.t, "/events", {"timestamp": _stamp(e.t), "level": _LOG_LEVEL[e.level],
                                              "message": e.message, "name": e.name, "file": "", "line": 0}))
        summary_line = _summary_line(diagnosis, results)
        if not diagnosis and run.get("outcome", "").lower().endswith("failed"):
            summary_line = f"Failed evaluation: {results.get('error') or 'see run checks'}"
        messages.append((end_t, "/result", _queryable_result(results)))
        messages.append((end_t, "/diagnosis", _drop_empty({"summary": summary_line, "cans": diagnosis})))
        messages.extend((t, "/diagnostics", m) for t, m in _diagnostics(results, samples, diagnosis, end_t))
        for t, jpeg in _frames(run_dir, end_t, video_hz):
            messages.append((t, "/camera/review", {"timestamp": _stamp(t), "frame_id": "review_camera",
                                                    "data": base64.b64encode(jpeg).decode(), "format": "jpeg"}))
        for t, topic, message in sorted(messages, key=lambda m: m[0]):
            emit(topic, t, message)
        writer.add_metadata("desk_eval", {k: str(v) for k, v in _flat_metadata(run, invocation, results).items()})
        writer.finish()

    # Alloy's sidecar: flat scalars only (they become mission filters). The nested diagnosis is on /diagnosis
    # in the MCAP and in diagnosis.json beside it.
    metadata = {
        **_flat_metadata(run, invocation, results),
        "likely_cause": ",".join(sorted({d["likely"] for d in diagnosis})) or "none",
        "diagnosis_summary": summary_line,
    }
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    (folder / "diagnosis.json").write_text(json.dumps({
        "summary": summary_line, "cans": diagnosis,
        "topics": {topic: {"schema": topics[topic], "messages": counts.get(topic, 0)} for topic in topics},
    }, indent=2, default=str))
    return Mission(folder, path, metadata, counts, diagnosis)


def _flat_metadata(run: dict, invocation: dict, results: dict) -> dict:
    failures = [c.get("failure_reason") for c in results.get("cans", []) if not c.get("in_bin")]
    failed_checks = [c["criterion"] for c in results.get("checks", []) if not c.get("passed")]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = ""
    return {
        "source": "Antioch (Isaac Sim) desk-eval",
        "scenario": "clear_desk_mobile" if results.get("robot") in ("compact_franka", "ridgeback_franka") else "clear_desk",
        "robot": results.get("robot", "franka_pedestal"),
        "scene_asset": invocation.get("scene_asset"),
        "scene_version": invocation.get("scene_version"),
        "invocation_id": invocation.get("invocation_id"),
        "run_id": run.get("run_id"),
        "outcome": str(run.get("outcome", "")).lower().split(".")[-1],
        "seed": run.get("seed"),
        "drop_pattern": run.get("drop_pattern"),
        "xy_jitter_m": results.get("xy_jitter_m"),
        "cans_cleared": results.get("cans_cleared"),
        "cans_total": results.get("cans_total"),
        "failure_reasons": ",".join(sorted(set(failures))) or "none",
        "failed_checks": "; ".join(failed_checks) or "none",
        "clutter_contacts": len(results.get("clutter_contacts") or {}),
        "sim_seconds": results.get("sim_seconds"),
        "error": results.get("error") or "none",
        "exported_by_commit": commit,
    }


def export_invocation(invocation_dir: Path, out_root: Path, video_hz: float = 10.0) -> list[Mission]:
    summary = json.loads((invocation_dir / "summary.json").read_text())
    missions = []
    for run in summary["runs"]:
        run_dir = invocation_dir / run["run_id"]
        if not (run_dir / "trajectory.json").exists():
            print(f"skip    {run['run_id']}: no trajectory.json (artifacts not downloaded?)")
            continue
        missions.append(export_run(run_dir, run, summary, out_root, video_hz))
    return missions


# --------------------------------------------------------------------------------------------- upload

ALLOY_DATA_URL = "https://data.usealloy.ai"


def _load_alloy_env(env_file: Path = Path(".env")) -> None:
    """Take ALLOY_API_KEY / ALLOY_DATA_URL from .env unless they are already set in the environment."""
    import os

    if env_file.exists():
        for line in env_file.read_text().splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key in ("ALLOY_API_KEY", "ALLOY_DATA_URL") and key not in os.environ:
                os.environ[key] = value.strip().strip("'\"")
    os.environ.setdefault("ALLOY_DATA_URL", ALLOY_DATA_URL)


def upload_mission(mission: Mission, prefix: str = "desk-eval") -> dict:
    """Upload a mission's run.mcap and metadata.json to Alloy Storage.

    The folder is ``uploads/sdk-uploads/<prefix>/<mission>-<8 hex of the MCAP's sha256>/``: Storage cannot
    overwrite, so a changed export gets a new folder and re-uploading the same export is reported as such.

    The SDK sends the sidecar first, as Alloy expects. diagnosis.json stays local (the SDK takes only .mcap and
    metadata sidecars, and its content is already on /diagnosis in the MCAP).
    """
    import hashlib
    import shutil
    import tempfile

    from alloy import storage

    _load_alloy_env()
    digest = hashlib.sha256(mission.mcap.read_bytes()).hexdigest()[:8]
    name = f"{mission.folder.name}-{digest}"
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / name
        staged.mkdir()
        for file in ("metadata.json", "run.mcap"):
            shutil.copy2(mission.folder / file, staged / file)
        try:
            result = storage.upload_folder(staged, path=f"{prefix}/{name}")
        except storage.AlloyStorageConflictError:
            # A previous attempt may have written only the sidecar. Complete either missing file.
            for filename in ("metadata.json", "run.mcap"):
                try:
                    storage.upload_file(staged / filename, path=f"{prefix}/{name}")
                except storage.AlloyStorageConflictError:
                    pass
            return {"path": f"{prefix}/{name}", "prefix": f"uploads/sdk-uploads/{prefix}/{name}/", "keys": [],
                    "bytes": 0, "already_uploaded": True}
    return {"path": result.path, "prefix": result.prefix, "keys": [f.key for f in result.files],
            "bytes": result.total_bytes}

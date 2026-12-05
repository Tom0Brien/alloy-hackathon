"""Bind the simulation owner's trajectory artifact to a successful nominal run."""

import hashlib
import json
import math
from pathlib import Path

from adaptive.adapters.feedback import outcome_category
from adaptive.core import digest, number
from adaptive.evidence import condition_key
from adaptive.enrichment import vector


def restore_reference(batch, ledger):
    ref = batch.get("successful_reference")
    if ref is None:
        return None
    attempts = ledger["conditions"].get(condition_key([]), {}).get("attempts", {})
    witness = attempts.get(ref.get("run_id"), {})
    if (ledger.get("successful_reference_key") != digest(ref) or ref.get("task") != ledger["scope"]["task"]
            or ref.get("policy_version") != ledger["scope"]["policy_version"] or witness.get("outcome") != "successes"
            or witness.get("source") != "Antioch fixed-policy run" or witness.get("scene_version") != ref.get("scene_version")
            or witness.get("environment_id") != ref.get("environment_id")):
        raise ValueError("cached reference differs from the scoped successful trajectory evidence")
    return ref


def read_successful_reference(binding_path, batch, rows, scene):
    path = Path(binding_path)
    binding = json.loads(path.read_bytes())
    fields = ("run_id", "environment_id", "scene_asset", "scene_version", "policy_version", "task")
    if (not all(isinstance(binding.get(k), str) and binding[k] for k in fields)
            or binding.get("frame") != "registered_scene_z_up_m" or binding["task"] != scene.task):
        raise ValueError("trajectory requires the owner's run, scene, task and registered-metre frame binding")
    env = next((e for e in batch["environments"] if e["environment_id"] == binding["environment_id"]), None)
    if (not env or env["changes"] or batch.get("policy_version") != binding["policy_version"]
            or any(env.get(k) != binding[k] for k in ("scene_asset", "scene_version"))):
        raise ValueError("trajectory must match the nominal registered asset and controller")
    matches = [r for r in rows if all(r.get(k) == binding[k] for k in fields) and r.get("layout_verified") is True
               and r.get("source") == "Antioch fixed-policy run" and r.get("cohort") == "adaptive_stress"
               and not r.get("evidence_conflict") and outcome_category(r) == "successes"
               and (r.get("metrics") or {}).get("xy_jitter_m") == 0]
    if len(matches) != 1:
        raise ValueError("missing uniquely matched successful owner execution with verified initial layout")
    data = path.with_name("trajectory.json").read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if binding.get("sha256") != sha:
        raise ValueError("owner trajectory artifact digest mismatch")
    artifact = json.loads(data)
    samples = artifact.get("samples")
    if not isinstance(samples, list) or len(samples) < 2:
        raise ValueError("missing measured trajectory samples")
    geometry = scene.context["enrichment_geometry"]
    top = geometry["top_z_m"]
    task = artifact.get("task", {})
    if not number(task.get("support_top_z")) or abs(task["support_top_z"] - top) > 1e-5:
        raise ValueError("trajectory support height disagrees with the registered scene")
    for field, sign in (("support_min_xy", -1), ("support_max_xy", 1)):
        expected = [c + sign*w/2 for c,w in zip(geometry["xy"], geometry["size"])]
        if not vector(task.get(field), 2) or math.dist(task[field], expected) > 1e-5:
            raise ValueError("trajectory horizontal frame disagrees with the registered support")
    for entity in scene.entities.values():
        if entity.get("role") == "robot_base" and (not vector(task.get("mount"), 3)
                or math.dist(task["mount"][:2], entity["xy"]) > 1e-5):
            raise ValueError("trajectory robot start disagrees with the registered scene")
    valid = []
    last = -math.inf
    max_z = top + max(c["size_m"][2] for c in scene.capabilities.values() if c["op"] == "add_obstacle")
    for index, s in enumerate(samples):
        if not isinstance(s, dict) or not number(s.get("t")) or s["t"] <= last or not vector(s.get("hand"), 3):
            raise ValueError("invalid hand trajectory position or non-increasing timestamp")
        last = s["t"]
        x, y, z = s["hand"]
        if (index and top <= z <= max_z and
                all(abs(v-c) <= w/2 for v,c,w in zip((x,y), geometry["xy"], geometry["size"]))):
            valid.append([last,x,y,z])
    # Preserve measured positions only. A sparse sample intersection makes no continuous swept-volume claim.
    if len(valid) > 192:
        valid = [valid[round(i*(len(valid)-1)/191)] for i in range(192)]
    return dict(**{k: binding[k] for k in fields}, sha256=sha, frame=binding["frame"], channel="hand",
                sample_count=len(samples), initial_hand=samples[0]["hand"], samples=valid)

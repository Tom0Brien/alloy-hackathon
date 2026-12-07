"""Deterministic fixes applied before the agent: cheap, safe, and they clear most physics issues.

- settle-and-snap: run the physics and adopt each object's resting pose if it moved only a little
  (it was floating a few millimetres or slightly sunk into the table);
- mass: clamp implied density into a household range;
- drop objects that are too small to matter (reconstruction speckle).
The agent handles everything that needs judgement: labels, splits/merges, wrong shapes, roles.
"""

from __future__ import annotations

import numpy as np

from realsim.project import Run
from realsim.scene.build import write_outputs
from realsim.scene.spec import SceneSpec
from realsim.scene.validate import physics_check


def autofix(run: Run, rounds: int = 3) -> list[str]:
    changes: list[str] = []
    for _ in range(rounds):
        spec = SceneSpec.load(run.scene_json)
        write_outputs(spec, run)
        report = physics_check(run.scene / "scene.xml", spec)
        round_changes = []
        for o in spec.dynamic():
            st = report["objects"].get(o.id)
            if not st:
                continue
            moved = abs(st["drop_m"]) > 0.0015 or st["slide_m"] > 0.003 or st["rotation_deg"] > 1.0
            small = abs(st["drop_m"]) < 0.03 and st["slide_m"] < 0.03 and st["rotation_deg"] < 10
            if moved and small:
                o.pos = [float(v) for v in st["settled_pos"]]
                o.quat = [float(v) for v in st["settled_quat"]]
                o.source = "autofix"
                round_changes.append(f"{o.id}: snapped to settled pose (drop {st['drop_m']} m, "
                                     f"slide {st['slide_m']} m, rot {st['rotation_deg']} deg)")
        for o in list(spec.objects):
            if o.role != "dynamic":
                continue
            ext = o.half_extents() * 2
            if ext.max() < 0.012:
                spec.objects.remove(o)
                round_changes.append(f"{o.id}: removed (under 12 mm, reconstruction speckle)")
                continue
            vol = float(np.prod(np.maximum(ext, 1e-3)))
            density = (o.mass or 0) / vol
            if not 30 <= density <= 3000:
                o.mass = float(np.clip(vol * 250, 0.02, 5.0))
                round_changes.append(f"{o.id}: mass reset to {o.mass:.3f} kg (density was {density:.0f})")
        if not round_changes:
            break
        spec.save(run.scene_json, note="autofix: " + "; ".join(round_changes))
        changes += round_changes
    write_outputs(SceneSpec.load(run.scene_json), run)
    return changes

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
from realsim.scene.spec import Geom, SceneSpec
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
        # Observed resting at table height but beyond the reconstructed table edge (the camera never saw
        # that part of the table): it was supported in reality, so extend the tabletop under it.
        supports = spec.supports()
        if supports:
            slab = supports[0].collision[0]
            yaw = 2 * np.arctan2(slab.quat[3], slab.quat[0])
            Rt = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            top = slab.pos[2] + slab.size[2]
            lo = np.array(slab.pos[:2]) - slab.size[:2]
            hi = np.array(slab.pos[:2]) + slab.size[:2]
            grown = False
            for o in spec.dynamic():
                half = o.half_extents()
                if abs(o.pos[2] - half[2] - top) > 0.02:
                    continue
                c = Rt.T @ np.array(o.pos[:2])
                r = np.linalg.norm(half[:2]) + 0.02
                if (c - r < lo).any() or (c + r > hi).any():
                    lo, hi = np.minimum(lo, c - r), np.maximum(hi, c + r)
                    grown = True
                    round_changes.append(f"table: top extended under {o.id} (it rests beyond the reconstructed edge)")
            if grown:
                slab.size = [float((hi - lo)[0] / 2), float((hi - lo)[1] / 2), slab.size[2]]
                slab.pos = [float(v) for v in (lo + hi) / 2] + [slab.pos[2]]

        # Unstable with a mesh collider: fall back to a box of the same extents on the support. Noisy
        # meshes often have rounded or slanted bottoms; a box sits flat (the agent can refine later).
        for o in spec.dynamic():
            st = report["objects"].get(o.id)
            if not st or all(g.type != "mesh" for g in o.collision):
                continue
            if st["slide_m"] > 0.01 or st["rotation_deg"] > 5 or abs(st["drop_m"]) > 0.03:
                half = np.maximum(o.half_extents(), 0.005)
                o.collision = [Geom(type="box", size=half.tolist())]
                o.source = "autofix"
                round_changes.append(f"{o.id}: unstable mesh collider replaced by a {np.round(half * 2, 3).tolist()} m box")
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
    # Last resort: an object that still does not come to rest (interpenetrating reconstruction pieces
    # launch each other) is frozen as static scenery, so the robot's scene starts calm. Logged so the
    # agent can revisit it with a better collider.
    # Repeat: freezing one object can leave a neighbour that it was propping up, or overlapping, moving.
    spec = SceneSpec.load(run.scene_json)
    frozen = []
    for _ in range(3):
        write_outputs(spec, run)
        report = physics_check(run.scene / "scene.xml", spec)
        new = []
        for o in spec.dynamic():
            st = report["objects"].get(o.id)
            if st and (st["slide_m"] > 0.02 or st["rotation_deg"] > 10 or abs(st["drop_m"]) > 0.03):
                o.role = "static"
                o.source = "autofix"
                new.append(f"{o.id}: frozen as static (still moving after fixes: slide {st['slide_m']} m, "
                           f"rot {st['rotation_deg']} deg)")
        frozen += new
        if not new:
            break
    if frozen:
        spec.save(run.scene_json, note="autofix: " + "; ".join(frozen))
        changes += frozen
    write_outputs(SceneSpec.load(run.scene_json), run)
    return changes

"""Apply owner-declared cylinder corrections to a temporary copy before simulator ingest."""

import hashlib
import math
from pathlib import Path

from adaptive.core import number


def calibrated_input(capture, folder, side, source):
    from pxr import Usd, UsdGeom

    settings = side.get("adaptive", {})
    expected = settings.get("source_sha256")
    if expected and hashlib.sha256(capture.read_bytes()).hexdigest() != expected:
        raise ValueError("capture hash differs from the calibration sidecar")
    overrides = settings.get("target_overrides", {})
    if not overrides:
        return capture
    stage = Usd.Stage.Open(source.Flatten(False))
    for path, cfg in overrides.items():
        cylinder = UsdGeom.Cylinder(stage.GetPrimAtPath(path))
        if not cylinder or side.get("roles", {}).get(path) != "target":
            raise ValueError(f"correction requires a configured cylinder target at {path}")
        diameter, mass = cfg["diameter_m"], cfg["mass_kg"]
        if not all(number(v) and v > 0 for v in (diameter, mass, cfg["detected_diameter_m"])) or not cfg.get("provenance"):
            raise ValueError(f"invalid target correction at {path}")
        matrix = cylinder.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        radial = [matrix.GetRow3(i).GetLength() * 2 * cylinder.GetRadiusAttr().Get() for i in (0, 1)]
        if (cylinder.GetAxisAttr().Get() != "Z" or abs(matrix.GetRow3(2).GetNormalized()[2]) < 0.999999
                or not all(math.isclose(v, cfg["detected_diameter_m"], abs_tol=1e-6) for v in radial)):
            raise ValueError(f"detected upright cylinder dimensions disagree with the sidecar at {path}")
        cylinder.GetRadiusAttr().Set(cylinder.GetRadiusAttr().Get() * diameter / radial[0])
    directory = Path(folder) / "calibrated"
    directory.mkdir()
    dest = directory / (capture.stem + ".usda")
    dest.write_bytes(stage.GetRootLayer().ExportToString().encode("utf-8"))
    return dest


def finish_ingest(stage, report, side, source):
    """Complete proxy mass and omit generated legs when the capture already has a floor support."""
    from pxr import UsdGeom

    overrides = side.get("adaptive", {}).get("target_overrides", {})
    targets = {p.GetCustomDataByKey("task:index"): p for p in stage.Traverse()
               if p.GetCustomDataByKey("task:role") == "target"}
    applied = set()
    for i, can in enumerate(report["cans"]):
        path = can["from"]
        if path in overrides:
            cfg = overrides[path]
            if not math.isclose(2 * can["radius"], cfg["diameter_m"], abs_tol=1e-5):
                raise ValueError(f"simulator proxy lost diameter correction at {path}")
            targets[i].GetAttribute("physics:mass").Set(cfg["mass_kg"])
            can["mass"] = report["spec"]["cans"][i]["mass"] = cfg["mass_kg"]
            applied.add(path)
    if applied != set(overrides):
        raise ValueError("unmatched target correction")
    support, = (o for o in report["objects"] if o["role"] == "support")
    support_path = source.GetPrimAtPath(support["path"]).GetPath()
    for obj in report["objects"]:
        prim = source.GetPrimAtPath(obj["path"])
        rel = prim.GetRelationship("capture:attachedTo")
        if (rel and support_path in rel.GetTargets() and prim.GetAttribute("capture:joint").Get() == "fixed"
                and abs(obj["min_m"][2]) < 0.001 and abs(obj["max_m"][2] - support["min_m"][2]) < 0.001
                and stage.GetPrimAtPath("/Scene/DeskLegs")):
            stage.RemovePrim("/Scene/DeskLegs")
            report["warnings"] = [w for w in report["warnings"] if not w.startswith("desk has no legs in the capture;")]
            report["warnings"].append(f"Retained captured floor support {obj['path']}; omitted generated desk legs.")
    if source.GetPrimAtPath(support["path"]).IsA(UsdGeom.Cylinder):
        half = [s / 2 for s in report["spec"]["desk"]["size"]]
        for obj in report["objects"]:
            if obj["role"] == "clutter":
                # Conservative full projection, including tilted/rotated geometry.
                far = [max(abs(obj["min_m"][i]), abs(obj["max_m"][i])) for i in (0, 1)]
                if sum((x / r)**2 for x, r in zip(far, half)) > 1 + 1e-8:
                    raise ValueError(f"cannot confirm full clutter footprint on elliptical support: {obj['path']}")

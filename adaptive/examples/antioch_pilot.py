"""Preflight a generated batch, or dispatch it from the Antioch owner's configured checkout."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path


def check_stage(usd, spec):
    from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils
    layers, assets, missing = UsdUtils.ComputeAllDependencies(str(usd))
    if len(layers) != 1 or assets or missing:
        raise ValueError(f"{usd.name}: single-file asset push requires a self-contained scene")
    stage = Usd.Stage.Open(str(usd))
    root = stage.GetDefaultPrim()
    if (not root or root.GetCustomDataByKey("task:spec_name") != spec.name
            or UsdGeom.GetStageUpAxis(stage) != "Z" or UsdGeom.GetStageMetersPerUnit(stage) != 1):
        raise ValueError(f"{usd.name}: scene identity or frame mismatch")
    roles = {}
    for prim in stage.Traverse():
        role = prim.GetCustomDataByKey("task:role")
        if role:
            roles.setdefault(role, []).append(prim)
    if any(len(roles.get(role, [])) != 1 for role in ("support", "goal", "robot_base")):
        raise ValueError(f"{usd.name}: missing or ambiguous task role")
    if roles["robot_base"][0].GetCustomDataByKey("task:robot") != spec.robot.type:
        raise ValueError(f"{usd.name}: robot binding mismatch")
    for role in ("support", "clutter", "obstacle", "goal"):
        for obj in roles.get(role, []):
            if not any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(obj)):
                raise ValueError(f"{usd.name}: missing collision geometry at {obj.GetPath()}")
    targets = sorted(roles.get("target", []), key=lambda p: p.GetCustomDataByKey("task:index"))
    if [p.GetCustomDataByKey("task:index") for p in targets] != list(range(len(spec.cans))):
        raise ValueError(f"{usd.name}: target index mismatch")
    cache = UsdGeom.XformCache()
    for prim, can in zip(targets, spec.cans, strict=True):
        cylinder = UsdGeom.Cylinder(prim)
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"]).ComputeWorldBound(prim).ComputeAlignedRange()
        size = bounds.GetSize()
        actual = [*cache.GetLocalToWorldTransform(prim).ExtractTranslation(), *size,
                  prim.GetAttribute("physics:mass").Get()]
        expected = [*can.position, spec.desk.height + can.height / 2, 2*can.radius, 2*can.radius, can.height, can.mass]
        if (not cylinder or not prim.HasAPI(UsdPhysics.CollisionAPI) or not prim.HasAPI(UsdPhysics.RigidBodyAPI)
                or not all(a is not None and math.isclose(a, b, abs_tol=1e-6) for a, b in zip(actual, expected, strict=True))):
            raise ValueError(f"{usd.name}: target physics or world pose mismatch at {prim.GetPath()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--pipeline-root", required=True, type=Path)
    parser.add_argument("--dispatch", action="store_true", help="owner-approved cloud execution")
    args = parser.parse_args()
    folder = args.batch.resolve().parent
    root = args.pipeline_root.resolve()
    sys.path.insert(0, str(root))
    from pipeline.__main__ import ASSET_PREFIX, evaluate
    from pipeline.build_scene import scene_version
    from pipeline.spec import load_spec

    batch = json.loads(args.batch.read_text(encoding="utf-8"))
    jobs = []
    for row in batch["environments"]:
        key = row["environment_id"]
        spec = load_spec(folder / f"{key}.json")
        usd = folder / f"{key}.usda"
        if (key != spec.name or row["scene_asset"] != f"{ASSET_PREFIX}/{key}"
                or scene_version(usd) != row["scene_version"]):
            raise ValueError(f"export binding mismatch for {key}")
        check_stage(usd, spec)
        jobs.append((key, spec.scenario, usd, row["scene_asset"], row["scene_version"]))
    if len(jobs) != len({job[0] for job in jobs}):
        raise ValueError("duplicate environment ID")
    print(f"Verified {len(jobs)} standalone USDs, hashes, task roles, robot bindings and target poses/colliders.")
    if not args.dispatch:
        return

    import os
    import antioch
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--", "sim", "pipeline",
                                     "Dockerfile", "uv.lock"], text=True)
    if batch["policy_version"] != revision or dirty:
        parser.error("fixed policy requires the recorded clean pipeline checkout revision")
    os.chdir(root)
    results = folder / "results"
    results.mkdir(exist_ok=True)
    for key, scenario, usd, asset, version in jobs:
        destination = results / f"{key}.json"
        if destination.exists():
            saved = json.loads(destination.read_text(encoding="utf-8"))
            if (saved.get("environment_id"), saved.get("policy_version"), saved.get("scene_version")) != (key, revision, version):
                raise ValueError(f"existing summary binding mismatch for {key}")
            continue
        with antioch.Client() as client:
            client.asset.push(usd, name=asset, version=version, description=f"Adaptive evaluation {key}")
            check = client.scenario.run("scene_check", set={"scene_asset":asset, "scene_version":version},
                                        timeout="15m", stream=False)
            gate, = check.wait().runs
        outcome = str(gate.outcome).lower().split(".")[-1]
        evidence = dict(run_id=gate.scenario_run_id, outcome=outcome, results=gate.results or {})
        if outcome == "passed":
            summary = evaluate(scenario, asset, version, 1, 0.0, "15m", ["spread"])
        else:
            # A measured failing scene check is a geometry failure. An engine crash is unscorable.
            measured = "target_moves_m" in evidence["results"] or any(
                c.get("passed") is False for c in evidence["results"].get("checks", []))
            status = "invalid_environment" if outcome == "failed" and measured else "error"
            summary = dict(status=status, success=None, scene_asset=asset, scene_version=version)
        summary["scene_check"] = evidence
        summary.update(environment_id=key, policy_version=revision, source="Antioch fixed-policy run")
        tmp = destination.with_suffix(".tmp")
        tmp.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        tmp.replace(destination)


if __name__ == "__main__":
    main()

"""Preflight a generated batch, or dispatch it from the Antioch owner's configured checkout."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path


from adaptive.adapters.feedback import reported_insertions, reported_relocations


def runtime_layout(metrics, asset, version, spec, inserted=()):
    """Compare reported starts (after simulator settling) with the bound scene in metres."""
    expected = [[*c.position, spec.desk.height + c.height / 2] for c in spec.cans]
    records = metrics.get("cans") or []
    measured = {r.get("can"): r.get("start_m") for r in records if isinstance(r, dict)}
    starts = [measured.get(i) for i in range(len(expected))]
    valid = (metrics.get("scene_asset") == asset and metrics.get("scene_version") == version
             and metrics.get("xy_jitter_m") == 0 and len(records) == len(expected)
             and all(isinstance(p, list) and len(p) == 3 and
                     all(type(x) in (float, int) and math.isfinite(x) for x in p)
                     and math.dist(p, q) <= 0.002 for p, q in zip(starts, expected)))
    check = dict(verified=valid, tolerance_m=0.002, expected_start_m=expected, observed_start_m=starts)
    if inserted:
        check.update(expected_insertions=list(inserted), reported_clutter=metrics.get("clutter"),
                     verified=valid and reported_insertions(metrics, inserted))
    return check


def check_stage(usd, spec, changes=(), relocated=()):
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
    for edit in changes:
        if edit["field"] != "add_obstacle":
            continue
        from adaptive.enrichment import bounds_for
        key = edit["entity"]
        blocks = [b for b in spec.clutter if b.name == key]
        if len(blocks) != 1:
            raise ValueError(f"{usd.name}: inserted clutter {key} missing or ambiguous")
        from adaptive.adapters.enrichment import verify_block
        verify_block(stage, blocks[0])
        lo, hi = bounds_for(edit["value"])
        if math.dist(lo, blocks[0].min) > 1e-6 or math.dist(hi, blocks[0].max) > 1e-6:
            raise ValueError(f"{usd.name}: inserted box {key} disagrees with realised geometry")
    if relocated:
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        observed = []
        for expected in relocated:
            p = stage.GetPrimAtPath(expected["prim"])
            if (not p or p.GetCustomDataByKey("task:role") != "clutter" or not p.HasAPI(UsdPhysics.CollisionAPI)
                    or UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is False):
                raise ValueError(f"{usd.name}: missing relocated protected collider")
            bounds = cache.ComputeWorldBound(p).ComputeAlignedRange()
            name = p.GetCustomDataByKey("task:name")
            if not any(b.name == name and list(b.min) == expected["min"] and list(b.max) == expected["max"]
                       for b in spec.clutter):
                raise ValueError(f"{usd.name}: relocated bounds disagree with SceneSpec")
            observed.append(dict(name=f"{name}@{p.GetName()}", min=list(bounds.GetMin()), max=list(bounds.GetMax())))
        if not reported_relocations(observed, relocated):
            raise ValueError(f"{usd.name}: relocated geometry disagrees with manifest")
    targets = sorted(roles.get("target", []), key=lambda p: p.GetCustomDataByKey("task:index"))
    if [p.GetCustomDataByKey("task:index") for p in targets] != list(range(len(spec.cans))):
        raise ValueError(f"{usd.name}: target index mismatch")
    cache = UsdGeom.XformCache()
    mount = cache.GetLocalToWorldTransform(roles["robot_base"][0])
    expected_mount = ([*spec.robot.start[:2], 0.0] if spec.mobile else
                      [*spec.mount.position, spec.mount.top(spec.desk)])
    yaw = math.atan2(mount[0][1], mount[0][0])
    if (math.dist(mount.ExtractTranslation(), expected_mount) > 1e-6
            or abs(math.remainder(yaw - (spec.robot.start[2] if spec.mobile else 0), 2*math.pi)) > 1e-6):
        raise ValueError(f"{usd.name}: robot transform mismatch")
    goal = roles["goal"][0]
    lo, hi = (goal.GetCustomDataByKey(k) for k in ("task:goal_min", "task:goal_max"))
    if lo is None or hi is None or any(l >= h for l, h in zip(lo, hi)):
        raise ValueError(f"{usd.name}: missing or empty success volume")
    if math.dist([(lo[i]+hi[i])/2 for i in (0, 1)], spec.bin.center) > 1e-6:
        raise ValueError(f"{usd.name}: goal centre mismatch")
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


def check_cached_binding(saved, key, revision, asset, version, task, inserted, relocated=()):
    expected = (key, revision, asset, version)
    binding = tuple(saved.get(k) for k in ("environment_id", "policy_version", "scene_asset", "scene_version"))
    if binding != expected or saved.get("task") not in (None, task):
        raise ValueError(f"existing summary binding mismatch for {key}")
    if not saved.get("runs") and saved.get("status") not in {
        "invalid_environment", "unmatched_layout", "scene_check_failed", "error"
    }:
        raise ValueError(f"existing summary for {key} has no run or scene-check outcome")
    for run in saved.get("runs", []):
        metrics = run.get("results") or {}
        if any(k in metrics and metrics[k] != v for k, v in (("scene_asset", asset), ("scene_version", version))):
            raise ValueError(f"cached run asset binding mismatch for {key}")
        if (relocated and str(run.get("outcome", "")).lower().split(".")[-1] in {"passed", "failed"}
                and not reported_relocations(metrics.get("observed_clutter_bounds"), relocated)):
            raise ValueError(f"cached run lacks matching relocated clutter bounds for {key}")
        if (inserted and str(run.get("outcome", "")).lower().split(".")[-1] in {"passed", "failed"}
                and not reported_insertions(metrics, inserted)):
            raise ValueError(f"cached run lacks runtime insertion evidence for {key}; review the owner artifacts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--pipeline-root", required=True, type=Path)
    parser.add_argument("--results-dir", type=Path, help="shared results folder for the nominal control and its live batch")
    parser.add_argument("--dispatch", action="store_true", help="owner-approved cloud execution")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--environment-id", help="preflight or dispatch exactly one manifest environment")
    subset.add_argument("--pilot-three", action="store_true", help="run one control and both realised extrema of one recipe")
    subset.add_argument("--baseline-only", action="store_true", help="verify the nominal task before the two variations")
    args = parser.parse_args()
    folder = args.batch.resolve().parent
    root = args.pipeline_root.resolve()
    sys.path.insert(0, str(root))
    from pipeline.__main__ import ASSET_PREFIX, evaluate
    from pipeline.build_scene import scene_version
    from pipeline.spec import load_spec

    batch = json.loads(args.batch.read_text(encoding="utf-8"))
    rows = batch["environments"]
    if args.environment_id is not None:
        rows = [r for r in rows if r["environment_id"] == args.environment_id]
        if len(rows) != 1:
            parser.error("--environment-id must match exactly one manifest row")
    if args.baseline_only:
        rows = [r for r in rows if r["factor"] is None][:1]
        if not rows:
            parser.error("batch has no nominal control")
    if args.pilot_three:
        controls = [r for r in rows if r["factor"] is None]
        neutral = {r["factor"]: (1 if r["op"] == "scale_property" else 0) for r in batch["recipes"]}
        varied = sorted((r for r in rows if r["factor"] and abs(r["parameter"] - neutral[r["factor"]]) > 1e-9),
                        key=lambda r: r["parameter"])
        if (not controls or len({r["factor"] for r in varied}) != 1 or len(varied) < 2
                or varied[0]["changes"] == varied[-1]["changes"]):
            parser.error("--pilot-three requires a control and two distinct variations of a single factor")
        control = controls[0]
        rows = [control, varied[0], varied[-1]]
    jobs = []
    for row in rows:
        key = row["environment_id"]
        spec = load_spec(folder / f"{key}.json")
        usd = folder / f"{key}.usda"
        if (key != spec.name or row["scene_asset"] != f"{ASSET_PREFIX}/{key}"
                or scene_version(usd) != row["scene_version"]):
            raise ValueError(f"export binding mismatch for {key}")
        relocated = row.get("relocated_clutter", [])
        check_stage(usd, spec, row["changes"], relocated)
        inserted = [e["entity"] for e in row["changes"] if e["field"] == "add_obstacle"]
        jobs.append((key, spec, usd, row["scene_asset"], row["scene_version"], inserted, relocated))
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
    results = args.results_dir.resolve() if args.results_dir else folder / "results"
    results.mkdir(parents=True, exist_ok=True)
    os.chdir(root)
    for key, spec, usd, asset, version, inserted, relocated in jobs:
        destination = results / f"{key}.json"
        if destination.exists():
            saved = json.loads(destination.read_text(encoding="utf-8"))
            check_cached_binding(saved, key, revision, asset, version, batch.get("task"), inserted, relocated)
            continue
        with antioch.Client() as client:
            client.asset.push(usd, name=asset, version=version, description=f"Adaptive evaluation {key}")
            check = client.scenario.run("scene_check", set={"scene_asset":asset, "scene_version":version},
                                        timeout="15m", stream=False)
            gate, = check.wait().runs
        outcome = str(gate.outcome).lower().split(".")[-1]
        evidence = dict(run_id=gate.scenario_run_id, outcome=outcome, results=gate.results or {})
        bound = (evidence["results"].get("scene_asset"), evidence["results"].get("scene_version")) == (asset, version)
        visible = reported_insertions(evidence["results"], inserted)
        if outcome == "passed" and bound and visible:
            summary = evaluate(spec.scenario, asset, version, 1, 0.0, "15m", ["spread"])
            for run in summary["runs"]:
                metrics = run.setdefault("results", {})
                run["layout_check"] = runtime_layout(metrics, asset, version, spec, inserted)
                if relocated:
                    # evaluate() downloads each run's original artifacts below its invocation/run directory.
                    record = run["layout_check"]
                    artifacts = Path("outputs") / summary["invocation_id"] / run["run_id"]
                    paths = list(artifacts.rglob("trajectory.json"))
                    if len(paths) == 1:
                        try:
                            trajectory = json.loads(paths[0].read_bytes())
                            metrics["observed_clutter_bounds"] = trajectory["task"]["clutter"]
                        except (OSError, ValueError, TypeError, KeyError):
                            pass
                    record["relocated_clutter_verified"] = reported_relocations(metrics.get("observed_clutter_bounds"), relocated)
                    record["verified"] = record["verified"] and record["relocated_clutter_verified"]
        else:
            # A measured failing scene check is a geometry failure. An engine crash is unscorable.
            measured = "target_moves_m" in evidence["results"] or any(
                c.get("passed") is False for c in evidence["results"].get("checks", []))
            status = "invalid_environment" if outcome == "failed" and measured and bound else "error"
            if inserted and bound and outcome == "passed" and not visible:
                status = "unmatched_layout"
            elif inserted and bound and outcome == "failed":
                status = "scene_check_failed"  # Preserve the gate diagnostics for independent attribution.
            summary = dict(status=status, success=None, scene_asset=asset, scene_version=version)
        summary["scene_check"] = evidence
        summary.update(environment_id=key, policy_version=revision, task=batch.get("task"),
                       source="Antioch fixed-policy run")
        tmp = destination.with_suffix(".tmp")
        tmp.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        tmp.replace(destination)


if __name__ == "__main__":
    main()

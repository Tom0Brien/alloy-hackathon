"""Read canonical records or team summary.json wrapped with an explicit environment ID."""


def feasibility(*sources):
    # This field must come from a task-independent check. A policy's own failure reason is insufficient.
    for source in sources:
        evidence = source.get("feasibility_evidence")
        if not evidence or isinstance(evidence, dict) and evidence.get("independent") is False:
            continue
        value = source.get("feasibility", source.get("feasible"))
        if value is True or value in ("feasible", "reachable"):
            return "feasible"
        if value is False or value in ("infeasible", "unreachable"):
            return "infeasible"
    return "unknown"


def normalise_feedback(raw):
    if isinstance(raw, list):
        return [row for item in raw for row in normalise_feedback(item)]
    if "runs" in raw:
        records = []
        for run in raw["runs"]:
            metrics = run.get("results") or {}
            outcome = str(run.get("outcome", "")).lower().split(".")[-1]
            count, total = (metrics.get(k, run.get(k)) for k in ("cans_cleared", "cans_total"))
            success = None
            status = "unknown"
            if run.get("error") or metrics.get("error") or outcome in {"error", "errored", "cancelled", "timeout", "timed_out"}:
                status = "error"
            elif outcome in {"passed", "failed"} and type(count) is int and type(total) is int and 0 <= count <= total and total > 0:
                gap_violation = any(type(metrics.get(k)) in (float, int) and metrics[k] < 0 for k in
                                    ("min_base_desk_gap_m", "min_base_obstacle_gap_m"))
                task_failed = count < total or bool(metrics.get("clutter_contacts")) or bool(metrics.get("route_failures")) or gap_violation
                if (outcome == "failed") == task_failed:
                    status, success = "completed", not task_failed
            if status != "error" and (metrics.get("environment_valid") is False or run.get("status") == "invalid_environment"):
                status, success = "invalid_environment", None
            if status == "completed" and metrics.get("xy_jitter_m", 0) != 0:
                status, success = "unmatched_layout", None
            if status == "completed" and run.get("layout_check", {}).get("verified") is False:
                status, success = "unmatched_layout", None
            records.append(dict(environment_id=run.get("environment_id", raw.get("environment_id")),
                                policy_version=run.get("policy_version", raw.get("policy_version")),
                                cohort=run.get("cohort", raw.get("cohort", "adaptive_stress")),
                                condition=run.get("condition", raw.get("condition")),
                                feasibility=feasibility(metrics, run, raw), source=raw.get("source", "unspecified"),
                                feasibility_evidence=metrics.get("feasibility_evidence") or run.get("feasibility_evidence") or raw.get("feasibility_evidence"),
                                controller_mode=metrics.get("drop_pattern", run.get("drop_pattern")),
                                status=status, success=success, reasons=run.get("failures"),
                                run_id=run.get("run_id"), metrics=metrics))
            records[-1].update(scene_asset=metrics.get("scene_asset", raw.get("scene_asset")),
                               scene_version=metrics.get("scene_version", raw.get("scene_version")))
        return records
    status = "error" if raw.get("error") else raw.get("status", "unknown")
    if status == "simulator_error":
        status = "error"
    if status != "error" and raw.get("environment_valid") is False:
        status = "invalid_environment"
    success = raw.get("success")
    return [dict(environment_id=raw.get("environment_id"), policy_version=raw.get("policy_version"),
                 feasibility=feasibility(raw), feasibility_evidence=raw.get("feasibility_evidence"),
                 source=raw.get("source", "unspecified"),
                 cohort=raw.get("cohort", "adaptive_stress"),
                 condition=raw.get("condition"),
                 status=status, success=success if status == "completed" and type(success) is bool else None,
                 reasons=raw.get("reasons"), metrics=raw.get("metrics"), controller_mode=raw.get("controller_mode"),
                 run_id=raw.get("run_id"), scene_asset=raw.get("scene_asset"), scene_version=raw.get("scene_version"))]


def join_team_results(batch, rows):
    """Resolve only unambiguous published asset versions. Several controls may share one asset."""
    by_asset = {}
    by_id = {env["environment_id"]: env for env in batch["environments"]}
    for env in by_id.values():
        if env.get("scene_version"):
            by_asset.setdefault((env["scene_asset"], env["scene_version"]), []).append(env["environment_id"])
    run_ids = set()
    for row in rows:
        run_id = row.get("run_id")
        if run_id and run_id in run_ids:
            raise ValueError(f"duplicate simulation run {run_id}")
        if run_id:
            run_ids.add(run_id)
        binding = row.get("scene_asset"), row.get("scene_version")
        if any(binding) and not all(binding):
            raise ValueError("incomplete result binding: supply both scene_asset and scene_version")
        if row.get("source") == "Antioch fixed-policy run" and not all(binding):
            raise ValueError("owner result is missing the published asset and version")
        if not all(binding):
            continue
        matches = by_asset.get(binding, [])
        env = by_id.get(row["environment_id"])
        if env and env.get("scene_version") and row["environment_id"] not in matches:
            raise ValueError("result asset version conflicts with its environment ID")
        if not row["environment_id"] and len(matches) == 1:
            row["environment_id"] = matches[0]
    return rows

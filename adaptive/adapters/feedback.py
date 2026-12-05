"""Read canonical records or team summary.json wrapped with an explicit environment ID."""


import math


def violated_bound(witness):
    value, bound = witness.get("value"), witness.get("bound")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (value, bound)):
        return False
    if not isinstance(witness.get("unit"), str) or not witness["unit"].strip():
        return False
    relation = witness.get("required_relation")
    return (relation == "<=" and value > bound) or (relation == ">=" and value < bound)


def assess_evidence(row):
    """Consume owner attestations. A reason string or a planner diagnostic is never a witness."""
    row["feasibility"] = "unknown"
    accepted, issues = [], []
    evidence = row.get("feasibility_evidence")
    witnesses = evidence if isinstance(evidence, list) else [evidence] if evidence else []
    for witness in witnesses:
        if not isinstance(witness, dict) or witness.get("independent") is not True:
            issues.append("missing structured independent witness")
            continue
        if any(not row.get(k) or witness.get(k) != row[k] for k in ("environment_id", "scene_version", "task")):
            issues.append("missing or mismatched environment, asset version or task")
            continue
        if not isinstance(witness.get("source"), str) or not witness["source"].strip() or witness.get("scope") != "complete_task":
            issues.append("missing witness source or complete task scope")
            continue
        if (witness.get("kind") == "reference_execution" and witness.get("status") == "completed"
                and witness.get("success") is True and witness.get("equivalent_setup") is True and witness.get("run_id")
                and witness["run_id"] != row.get("run_id")):
            accepted.append("feasible")
        elif (witness.get("kind") == "necessary_constraint" and witness.get("constraint_id")
              and witness.get("violated") is True and witness.get("method") in {"measurement", "analytic_bound"}
              and violated_bound(witness)):
            accepted.append("infeasible")
        else:
            issues.append("no completed reference or independently violated necessary constraint")
    verdicts = set(accepted)
    conflict = len(verdicts) > 1 or ("infeasible" in verdicts and row.get("success") is True)
    if not conflict and len(verdicts) == 1:
        row["feasibility"] = accepted[0]
    if conflict:
        issues.append("contradictory feasibility evidence")
    row.update(evidence_issues=issues, evidence_conflict=conflict)
    return row


def outcome_category(row):
    if row["status"] == "error":
        return "simulator_error"
    if row["status"] == "invalid_environment":
        return "invalid_environment"
    if row.get("binding_issue"):
        return "unscored"
    if row["status"] == "completed" and row.get("success") is True:
        return "successes"
    if row["status"] in {"completed", "infeasible", "environment_infeasible"} and row.get("feasibility") == "infeasible":
        return "environment_infeasible"
    if row["status"] != "completed" or row.get("success") is not False:
        return "unscored"
    return "failure_on_feasible" if row.get("feasibility") == "feasible" else "failure_attribution_unknown"


def witnesses(*sources):
    items = []
    for source in sources:
        value = source.get("feasibility_evidence")
        for item in value if isinstance(value, list) else [value]:
            if item and item not in items:
                items.append(item)
    return items


def feasibility(*sources):
    """Compatibility accessor. Legacy free text is still readable as unverified evidence."""
    binding = {k: v for source in reversed(sources) for k, v in source.items() if v is not None}
    binding["feasibility_evidence"] = witnesses(*sources)
    return assess_evidence(binding)["feasibility"]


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
            if run.get("error") or metrics.get("error") or outcome in {"error", "errored", "cancelled"}:
                status = "error"
            elif (outcome == "task_timeout" or (outcome in {"timeout", "timed_out", "failed"}
                  and metrics.get("timeout_scope") == "task")):
                status, success = "completed", False
            elif outcome in {"timeout", "timed_out"}:
                status = ("error" if metrics.get("timeout_scope") in {"simulator", "infrastructure"}
                          or raw.get("source") == "Antioch fixed-policy run" else "unknown_timeout")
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
                                task=run.get("task", raw.get("task")), source=raw.get("source", "unspecified"),
                                feasibility_evidence=witnesses(metrics, run, raw),
                                controller_mode=metrics.get("drop_pattern", run.get("drop_pattern")),
                                layout_verified=run.get("layout_check", {}).get("verified"),
                                status=status, success=success, reasons=run.get("failures"),
                                run_id=run.get("run_id"), metrics=metrics))
            records[-1].update(scene_asset=metrics.get("scene_asset", raw.get("scene_asset")),
                               scene_version=metrics.get("scene_version", raw.get("scene_version")))
        return [assess_evidence(r) for r in records]
    status = "error" if raw.get("error") else raw.get("status", "unknown")
    if status in {"simulator_error", "infrastructure_error", "simulator_timeout"}:
        status = "error"
    if status in {"timeout", "timed_out"} and raw.get("timeout_scope") != "task":
        status = "error" if raw.get("timeout_scope") in {"simulator", "infrastructure"} else "unknown_timeout"
    if status != "error" and raw.get("environment_valid") is False:
        status = "invalid_environment"
    success = raw.get("success")
    if status == "task_timeout" or (status in {"timeout", "timed_out"} and raw.get("timeout_scope") == "task"):
        status, success = "completed", False
    return [assess_evidence(dict(environment_id=raw.get("environment_id"), policy_version=raw.get("policy_version"),
                 task=raw.get("task"), feasibility_evidence=raw.get("feasibility_evidence"),
                 source=raw.get("source", "unspecified"),
                 cohort=raw.get("cohort", "adaptive_stress"),
                 condition=raw.get("condition"),
                 status=status, success=success if status == "completed" and type(success) is bool else None,
                 reasons=raw.get("reasons"), metrics=raw.get("metrics"), controller_mode=raw.get("controller_mode"),
                 run_id=raw.get("run_id"), scene_asset=raw.get("scene_asset"), scene_version=raw.get("scene_version")))]


def reported_insertions(metrics, names):
    # The controller reports task:name@USD_prim_name for each discovered protected box.
    labels = metrics.get("clutter")
    return not names or (isinstance(labels, list) and all(f"{k}@{k}" in labels for k in names))


def reported_relocations(records, expected):
    """The compact controller records these registered-world AABBs in trajectory.json.task.clutter."""
    if not expected:
        return True
    if not isinstance(records, list):
        return False
    for box in expected:
        matches = [item for item in records if isinstance(item, dict) and item.get("name") == box["name"]]
        if len(matches) != 1:
            return False
        for face in ("min", "max"):
            actual = matches[0].get(face)
            if (not isinstance(actual, list) or len(actual) != 3
                    or any(type(x) not in (int, float) or not math.isfinite(x) or abs(x-y) > 0.000051
                           for x, y in zip(actual, box[face], strict=True))):
                return False
    return True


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
        if env and row["environment_id"] not in matches and (env.get("scene_version") or row.get("source") == "Antioch fixed-policy run"):
            raise ValueError("result asset version conflicts with its environment ID")
        if not row["environment_id"] and len(matches) == 1:
            row["environment_id"] = matches[0]
    for row in rows:
        env = by_id.get(row.get("environment_id"))
        if env:
            inserted = [e["entity"] for e in env.get("changes", []) if e["field"] == "add_obstacle"]
            if (row.get("source") == "Antioch fixed-policy run" and row.get("status") == "completed"
                    and not reported_insertions(row.get("metrics") or {}, inserted)):
                row.update(status="unmatched_layout", success=None, binding_issue="missing runtime inserted clutter")
            if (row.get("source") == "Antioch fixed-policy run" and row.get("status") == "completed"
                    and not reported_relocations((row.get("metrics") or {}).get("observed_clutter_bounds"),
                                                 env.get("relocated_clutter", []))):
                row.update(status="unmatched_layout", success=None, binding_issue="missing or mismatched runtime relocated clutter bounds")
            if batch.get("task") and row.get("task") not in (None, batch["task"]):
                raise ValueError("result task differs from manifest")
            row["task"] = batch.get("task") or row.get("task")
            if row.get("source") == "Antioch fixed-policy run" and (
                    not row.get("policy_version") or row["policy_version"] != batch.get("policy_version")):
                raise ValueError("owner controller revision missing or mismatched")
            assess_evidence(row)
            if row.get("feasibility_evidence") and not env.get("scene_version"):
                row["feasibility"] = "unknown"
                row["evidence_issues"].append("manifest has no registered asset version for this witness")
    successful = {(r.get("environment_id"), r.get("scene_version"), r.get("task")) for r in rows
                  if outcome_category(r) == "successes"}
    for row in rows:
        binding = row.get("environment_id"), row.get("scene_version"), row.get("task")
        if row.get("feasibility") == "infeasible" and all(binding) and binding in successful:
            row.update(feasibility="unknown", evidence_conflict=True)
            row["evidence_issues"].append("completed success on the same bound task")
    return rows

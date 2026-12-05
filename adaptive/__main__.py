"""Generate a local batch or refine it with feedback. Never dispatches simulation."""

from copy import deepcopy
import argparse
import json
import hashlib
import subprocess
import tempfile
from time import perf_counter
from pathlib import Path

from adaptive.adapters.feedback import join_team_results, normalise_feedback
from adaptive.adapters.scene import SceneAdapter, export_batch, team_reader, team_usda_writer, ingest_adapter
from adaptive.adapters.usda import CaptureAdapter
from adaptive.adapters.capture import DetectionAdapter
from adaptive.adapters.enrichment import configure as configure_enrichment
from adaptive.adapters.trajectory import read_successful_reference, restore_reference
from adaptive.enrichment import add_reference_regions, trace_hits
from adaptive.core import digest, generate_batch
from adaptive.evidence import empty_ledger, legacy_findings, reconsider, register, update_ledger
from adaptive.planner import allocate, recommend, review_suggestion, describe_probe, enrichment_scope
from adaptive.designer import propose_variations
from adaptive.report import summarise


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene")
    parser.add_argument("out", help="new output directory")
    parser.add_argument("--team-spec", help="trusted path to the current pipeline/spec.py")
    parser.add_argument("--also-usda", action="store_true", help="also run the team's local SceneSpec USD builder")
    parser.add_argument("--sidecar", help="team reconstruction ingest metadata for USD input")
    parser.add_argument("--robot", help="owner's robot binding for reconstruction ingest, e.g. compact_franka")
    parser.add_argument("--capture-exporter", type=Path, help="trusted capture/objects.js for detector JSON to simulation")
    parser.add_argument("--node", default="node", help="Node executable for the upstream JavaScript exporter")
    parser.add_argument("--task")
    parser.add_argument("--policy-version", help="identifier of the fixed evaluator policy")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--max-factors", type=int, help="cap simultaneous hypotheses for a small pilot")
    designer = parser.add_mutually_exclusive_group()
    designer.add_argument("--offline", action="store_true")
    designer.add_argument("--require-openai", action="store_true", help="fail if live structured discovery is unavailable")
    designer.add_argument("--reuse-design", help="sample the frozen initial manifest's recipes for a comparison")
    parser.add_argument("--enrichment-domain", help="operating-domain JSON authorising static box insertion")
    parser.add_argument("--reference-trajectory", help="owner binding JSON beside the downloaded successful trajectory.json")
    parser.add_argument("--enrichment-only", action="store_true", help="restrict this pilot to authorised insertion hypotheses")
    parser.add_argument("--previous", help="previous batch.json")
    parser.add_argument("--feedback", nargs="+", help="one or more canonical result files or pipeline summaries")
    args = parser.parse_args()
    if args.robot and not args.team_spec:
        parser.error("--robot requires --team-spec for reconstruction ingest")
    if args.capture_exporter and (not args.team_spec or Path(args.scene).suffix.lower() != ".json"):
        parser.error("--capture-exporter requires detector JSON and --team-spec")
    if Path(args.scene).suffix.lower() in {".usda", ".usd", ".usdc", ".usdz"}:
        if args.team_spec:
            adapter = ingest_adapter(args.scene, args.sidecar, args.team_spec, args.task, args.robot)
            args.also_usda = True
        else:
            if args.sidecar:
                parser.error("--sidecar requires --team-spec for reconstruction ingest")
            adapter = CaptureAdapter(Path(args.scene), args.task)
    else:
        raw = read(args.scene)
        if "objects" in raw and "desk_width_cm" in raw:
            if args.team_spec:
                if not args.capture_exporter:
                    parser.error("simulation export needs --capture-exporter path/to/capture/objects.js or the downloaded USDA")
                source = Path(args.scene)
                side = Path(args.sidecar) if args.sidecar else source.with_suffix(".ingest.json")
                with tempfile.TemporaryDirectory() as tmp:
                    usd = Path(tmp) / source.with_suffix(".usda").name
                    bridge = Path(__file__).parent / "adapters/detector_export.js"
                    try:
                        rendered = subprocess.check_output([args.node, bridge, args.capture_exporter, source])
                    except FileNotFoundError:
                        parser.error("Node is required for detector JSON export. Set --node or use the downloaded USDA.")
                    usd.write_bytes(rendered)
                    adapter = ingest_adapter(usd, side if side.exists() or args.sidecar else None, args.team_spec, args.task,
                                             args.robot)
                review = {k: raw[k] for k in ("accepted", "review", "revisions") if k in raw}
                adapter.scene.context["detector_review"] = review
                adapter.capture_report["detector_review"] = review
                for key, path in (("detector_json", source), ("exporter", args.capture_exporter)):
                    adapter.capture_report["inputs"][key] = dict(name=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                args.also_usda = True
            else:
                if args.sidecar:
                    parser.error("--sidecar requires --team-spec")
                adapter = DetectionAdapter(raw, args.task)
        else:
            if args.capture_exporter or args.sidecar or args.robot:
                parser.error("reconstruction options require a capture USD or detector JSON")
            adapter = SceneAdapter(raw, reader=team_reader(args.team_spec) if args.team_spec else None,
                                   task=args.task)
    domain_version = None
    if args.enrichment_only and not args.enrichment_domain:
        parser.error("--enrichment-only requires --enrichment-domain")
    if args.enrichment_domain:
        try:
            domain_version = configure_enrichment(adapter, read(args.enrichment_domain), args.team_spec)
        except ValueError as exc:
            adapter.unsupported["add_obstacle"] = str(exc)
    if bool(args.previous) != bool(args.feedback):
        parser.error("--previous and --feedback must be supplied together")
    if args.reference_trajectory and not (domain_version and args.previous):
        parser.error("--reference-trajectory requires an authorised enrichment domain and bound previous results")
    reference = None
    previous, findings, audit, report = None, {}, {}, {}
    policy, controller_mode = args.policy_version, None
    ledger = None
    if args.previous:
        batch = read(args.previous)
        if batch["scene_key"] != adapter.scene.key:
            parser.error("previous batch used a different baseline or task")
        if batch.get("enrichment_domain_version") and batch["enrichment_domain_version"] != domain_version:
            parser.error("previous enrichment evidence requires its original operating domain")
        previous = batch["recipes"]
        feedback = join_team_results(batch, normalise_feedback([read(path) for path in args.feedback]))
        ids = {e["environment_id"] for e in batch["environments"]}
        scope = [r for r in feedback if r["environment_id"] in ids or r["cohort"] == "representative_held_out"]
        versions = {p for p in [policy, batch.get("policy_version"), *(r["policy_version"] for r in scope)] if p}
        modes = {v for v in [batch.get("controller_mode"), *(r["controller_mode"] for r in scope)] if v}
        if len(versions) > 1 or len(modes) > 1:
            parser.error("fixed policy or controller mode changed across the evaluation")
        policy, controller_mode = next(iter(versions), None), next(iter(modes), None)
        for row in scope:
            if ((policy and not row.get("policy_version")) or (controller_mode and not row.get("controller_mode"))):
                row["binding_issue"] = "fixed policy version or controller mode is missing"
        matched = sum(row["environment_id"] in ids for row in feedback)
        if not matched or len(scope) != len(feedback):
            parser.error("unmatched feedback: supply the correct manifest, asset version or explicit environment ID")
        audit = dict(received=len(feedback), matched=matched, source_files=[Path(p).name for p in args.feedback],
                     sources=sorted({r["source"] for r in scope}))
        scope_key = dict(scene_key=adapter.scene.key, task=adapter.scene.task,
                         policy_version=policy, controller_mode=controller_mode)
        ledger, findings = update_ledger(batch, feedback, scope_key)
        report = summarise(batch, feedback)
        reference = restore_reference(batch, ledger)
        if args.reference_trajectory:
            supplied = read_successful_reference(args.reference_trajectory, batch, scope, adapter.scene)
            if reference and reference["sha256"] != supplied["sha256"]:
                parser.error("use a separate experiment for another reference trajectory")
            reference = supplied
            ledger["successful_reference_key"] = digest(reference)
        if reference and not add_reference_regions(adapter.scene, reference):
            adapter.unsupported["observed_hand_samples"] = "No observed hand positions intersect the authorised heights and reference regions."
    experiment = None
    if args.reuse_design:
        frozen = read(args.reuse_design)
        if frozen.get("enrichment_domain_version") != domain_version:
            parser.error("frozen design requires the same enrichment domain")
        if args.previous or frozen["scene_key"] != adapter.scene.key or frozen.get("findings") or frozen.get("feedback"):
            parser.error("comparison requires an initial design for the same scene")
        if policy and frozen.get("policy_version") != policy:
            parser.error("comparison policy differs from initial design")
        policy = frozen.get("policy_version")
        recipes = frozen["recipes"]
        design = dict(source="frozen initial randomisation", original=frozen["designer"])
    else:
        ledger = ledger or empty_ledger(adapter.scene.key, adapter.scene.task, policy, controller_mode)
        register(ledger, [], adapter.unsupported)
        reconsider(ledger, adapter.scene.capabilities)
        experiment = recommend(adapter.scene, ledger, args.count, args.max_factors)
        if args.enrichment_only:
            enrichment_scope(adapter.scene, experiment, ledger)
        if experiment["eligible_factors"]:
            # Keep the request receipt immutable even when allocation annotates the final plan.
            proposals, design = propose_variations(adapter.scene, findings, previous, offline=args.offline,
                require_openai=args.require_openai, max_factors=experiment["maximum_factors"],
                experiment=deepcopy(experiment), hypotheses={k: {f: v for f, v in entry.items() if f != "environment_ids"}
                                                            for k, entry in ledger["hypotheses"].items()})
            register(ledger, proposals)
            review_suggestion(experiment, design.get("receipt", {}).get("experiment_suggestion"), ledger)
        else:
            proposals, design = [], dict(source="no executable variation", reason=experiment["limitations"])
        reconsider(ledger, adapter.scene.capabilities)
        recipes = allocate(adapter.scene, experiment, proposals, ledger, validate=adapter.validate)
        register(ledger, recipes)

    start = perf_counter()
    batch = generate_batch(adapter.scene, recipes, args.seed, args.count, adapter.validate,
                           initial=not (args.previous or args.reuse_design), experiment=experiment,
                           seen=ledger["conditions"] if ledger else (),
                           blocked=[key for key, c in ledger["conditions"].items()
                                    if any(a["outcome"] == "environment_infeasible" for a in c["attempts"].values())
                                    and not any(a["outcome"] == "successes" for a in c["attempts"].values())]
                           if ledger else ())
    seconds = perf_counter() - start
    valid, rejected = len(batch["environments"]), sum(batch["rejections"].values())
    batch["generation"] = dict(valid=valid, geometry_rejected=rejected,
                               valid_fraction=valid / (valid + rejected) if valid + rejected else None,
                               environments_per_second=valid / seconds, seconds=seconds)
    if experiment is not None:
        experiment["realised_budget"] = valid
        if valid < args.count:
            experiment["limitations"].append("The requested budget could not be filled with eligible valid conditions.")
        describe_probe(experiment, batch["environments"])
        batch.update(experiment=experiment, hypothesis_ledger=ledger)
    batch.update(designer=design, findings=legacy_findings(findings), experimental_findings=findings, feedback=audit, previous_condition_report=report,
                 policy_version=policy, controller_mode=controller_mode, task=adapter.scene.task,
                 capabilities=adapter.scene.capabilities, unsupported=adapter.unsupported)
    if reference:
        batch["successful_reference"] = reference
    if domain_version:
        for row in batch["environments"]:
            inserted = [e["entity"] for e in row["changes"] if e["field"] == "add_obstacle"]
            if inserted:
                row["enrichment_validation"] = dict(
                    entities=inserted, physical="full footprint on support; no initial overlap with registered occupancy",
                    operating_domain="asset, count, reference distance, region and minimum clearance checked",
                    simulator="team SceneSpec accepted" if adapter.team else "semantic JSON only",
                    robot_task_feasibility="unknown", execution="pending")
                if adapter.scene.capabilities[row["factor"]]["region"] == "observed_hand_samples":
                    row["enrichment_validation"]["observed_hand_hits"] = {
                        e["entity"]: trace_hits(adapter.scene, e["value"])[0] for e in row["changes"]}
        batch["enrichment_domain_version"] = domain_version
        batch["enrichment_domain"] = adapter.scene.context["enrichment_domain"]
        counts = {}
        for reason, n in batch["rejections"].items():
            kind = next((k for k in ("simulator compatibility", "physical", "domain", "evidence") if k + ":" in reason),
                        "adapter validation")
            counts[kind] = counts.get(kind, 0) + n
        batch["generation"].update(outer_candidate_rejections=counts, geometry_rejected=counts.get("physical", 0))
    if hasattr(adapter, "capture_report"):
        batch["capture"] = adapter.capture_report
    if args.also_usda and not (args.team_spec and adapter.team):
        parser.error("--also-usda requires SceneSpec input and --team-spec")
    writer = team_usda_writer(args.team_spec, adapter) if args.also_usda else None
    export_batch(adapter, batch, args.out, writer)
    print(json.dumps(dict(environments=valid, designer=design, findings=batch["findings"],
                          experiment_purpose=experiment["purpose"] if experiment else None, unsupported=adapter.unsupported)))


if __name__ == "__main__":
    main()

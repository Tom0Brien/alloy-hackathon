"""Generate a local batch or refine it with feedback. Never dispatches simulation."""

import argparse
import json
from pathlib import Path

from adaptive.adapters.feedback import join_team_results, normalise_feedback
from adaptive.adapters.scene import SceneAdapter, export_batch, team_reader, team_usda_writer
from adaptive.adapters.usda import CaptureAdapter
from adaptive.adapters.capture import DetectionAdapter
from adaptive.core import discover, generate_batch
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
    parser.add_argument("--task")
    parser.add_argument("--policy-version", help="identifier of the fixed evaluator policy")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--previous", help="previous batch.json")
    parser.add_argument("--feedback", help="JSON list of canonical results or annotated team summaries")
    args = parser.parse_args()
    if Path(args.scene).suffix.lower() == ".usda":
        adapter = CaptureAdapter(Path(args.scene), args.task)
    else:
        raw = read(args.scene)
        if "objects" in raw and "desk_width_cm" in raw:
            adapter = DetectionAdapter(raw, args.task)
        else:
            adapter = SceneAdapter(raw, reader=team_reader(args.team_spec) if args.team_spec else None,
                                   task=args.task)
    if bool(args.previous) != bool(args.feedback):
        parser.error("--previous and --feedback must be supplied together")
    previous, findings, audit, report = None, {}, {}, {}
    policy, controller_mode = args.policy_version, None
    if args.previous:
        batch = read(args.previous)
        if batch["scene_key"] != adapter.scene.key:
            parser.error("previous batch used a different baseline or task")
        previous = batch["recipes"]
        feedback = join_team_results(batch, normalise_feedback(read(args.feedback)))
        ids = {e["environment_id"] for e in batch["environments"]}
        scope = [r for r in feedback if r["environment_id"] in ids or r["cohort"] == "representative_held_out"]
        versions = {p for p in [policy, batch.get("policy_version"), *(r["policy_version"] for r in scope)] if p}
        modes = {v for v in [batch.get("controller_mode"), *(r["controller_mode"] for r in scope)] if v}
        if len(versions) > 1 or len(modes) > 1:
            parser.error("fixed policy or controller mode changed across the evaluation")
        policy, controller_mode = next(iter(versions), None), next(iter(modes), None)
        matched = sum(row["environment_id"] in ids for row in feedback)
        if not matched:
            parser.error("no feedback IDs matched the previous batch")
        audit = dict(received=len(feedback), matched=matched, source_file=Path(args.feedback).name,
                     sources=sorted({r["source"] for r in scope}))
        findings = discover(batch, feedback)
        report = summarise(batch, feedback)
    recipes, design = propose_variations(adapter.scene, findings, previous, offline=args.offline)
    batch = generate_batch(adapter.scene, recipes, args.seed, args.count, adapter.validate)
    batch.update(designer=design, findings=findings, feedback=audit, previous_condition_report=report,
                 policy_version=policy, controller_mode=controller_mode, task=adapter.scene.task,
                 capabilities=adapter.scene.capabilities, unsupported=adapter.unsupported)
    if args.also_usda and not (args.team_spec and adapter.team):
        parser.error("--also-usda requires SceneSpec input and --team-spec")
    writer = team_usda_writer(args.team_spec, adapter) if args.also_usda else None
    export_batch(adapter, batch, args.out, writer)
    print(json.dumps(dict(environments=args.count, designer=design, findings=findings, unsupported=adapter.unsupported)))


if __name__ == "__main__":
    main()

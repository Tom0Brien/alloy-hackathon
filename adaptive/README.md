# Adaptive evaluation

The experimental branch documents fixed-policy experiment selection in the [experiment design guide](EXPERIMENTS.md). For generated static distractors, the three-scene owner handoff and live OpenAI commands, see the [enrichment pilot](ENRICHMENT.md).

Use [the capture-to-Antioch handoff](BRIDGE.md) for the current teammate revisions, browser USD and detector JSON inputs, live discovery, pilot preflight and owner commands.

The generator varies one declared factor per environment, always from the trusted baseline. Each batch directory contains full realised scene files and a `batch.json` manifest with IDs, seed, edits, measured features, recipes, designer provenance and rejection counts. A new directory prevents an existing batch being overwritten. The manifest is written last.

## Run a local feedback loop

Run both batches and score them with the fixed synthetic evaluator in one command:

```sh
python -m adaptive.examples.demo
```

The command prints each batch's experimental purpose, selected factors, synthetic failure count and the directory containing the scenes, manifests and feedback. Pass a new directory as the final argument to choose where they are saved.

From the repository root, use Python 3.12. These commands use synthetic inspection outcomes and the offline designer.

```sh
python -m adaptive adaptive/examples/inspection.json batch1 --offline --policy-version fixture-v1 --count 200 --seed 18
python adaptive/examples/fixture_feedback.py batch1/batch.json fixture-feedback.json
python -m adaptive adaptive/examples/inspection.json batch2 --offline --policy-version fixture-v1 --count 200 --seed 18 --previous batch1/batch.json --feedback fixture-feedback.json
```

Inspect `batch2/batch.json` for `experiment.purpose`, the scoped `hypothesis_ledger`, `experimental_findings` and `previous_condition_report`. The fixed seed makes the sampling difference reproducible. For further rounds pass the immediately preceding manifest and its trial results.

With `OPENAI_API_KEY` set, omit `--offline` to invoke the OpenAI API once before sampling. `OPENAI_MODEL` overrides the default. The request contains normalised entities, task, capabilities, scene context, relationships and aggregate observations. An absent key, invalid recipe or API failure selects the labelled deterministic designer. It uses declared capabilities and role words from the task. Both designers obey the same bounds.

## Teammate handoff

The [conceptual audit](CONCEPTUAL_AUDIT.md) records the live cooling result, initial coverage change and supported spatial relations.

For the current reconstruction-to-Antioch experiment, see the [eight-layout pilot commands](PILOT.md). They cover strict live OpenAI discovery, local preflight, owner dispatch, result intake and the equal-budget comparison.

| Source | Input and output |
| --- | --- |
| Pipeline SceneSpec JSON | Pass `--team-spec /path/to/current/pipeline/spec.py` from the trusted pipeline checkout. The adapter calls its current loader for baseline defaults and validates every realised scene. It preserves the pedestal or mobile configuration, bin surface and unrelated JSON fields. Target XY offsets use the simulator's existing ±5 cm jitter envelope. A target can opt into mass changes by supplying an explicit `editable_mass_scale` multiplier range around one. |
| Pipeline USDA | Add `--also-usda` to build the JSON variations locally with the teammate's current USD builder. The manifest records the asset name and content version for matching returned summaries. This path and the capture path require the optional `usd-core` bindings. |
| Captured workspace USD | For simulation, pass `--team-spec` and the capture, with its adjacent ingest sidecar or an explicit `--sidecar`. The team's loader registers the floor, adds task entities and returns a validated spec and flattened stage. The generator preserves captured geometry, changes the identified targets and exports the JSON plus the bound USDA. A capture alone uses the geometry-only adapter, which can translate captured assemblies. |
| Detector JSON or USDA | Pass the detector's centimetre-based `objects` response or its `detected-workspace.usda` export. The adapter preserves box/cylinder dimensions, tilt, yaw, height and relative part positions. It moves the arrangement as a group within conservative footprint bounds because the detector can split one item into several unnamed components. Inferred dimensions retain their status as estimates. A synthetic cylinder in the integration tests exercises the original capture exporter. |
| Other JSON scenes | See `examples/inspection.json`. Entity IDs, roles, XY positions, full footprint sizes, support links, numeric properties, task, relationships and context are optional. Each editable factor declares its entity, operation, axis or property and allowed range. Placement validation uses axis-aligned rectangles on a shared support. Missing occupancy measurements block translation. Unknown metadata survives projection. |

For example, with the pipeline checkout alongside this repository:

```sh
python -m adaptive ../pipeline-checkout/specs/mobile_desk.json mobile-eval --team-spec ../pipeline-checkout/pipeline/spec.py --also-usda --task "Clear all targets into the floor bin" --policy-version controller-v1
```

Use the exported JSON with the team's ordinary spec pipeline. For capture trials use the generated USDA to preserve the fitted geometry. Keep the downstream policy, drop pattern and other controller settings fixed. Set simulator-side XY jitter to zero so the tested poses match the manifest.

## Feedback and interpretation

Supply a JSON list of trial records or pipeline summary objects. A canonical record can look like this:

```json
{"environment_id":"env-...","policy_version":"controller-v1","status":"completed","success":false,"feasibility":"unknown","reasons":["dropped"],"metrics":{}}
```

A pipeline summary can carry `environment_id` at the top level or on each run. New USD exports bind a unique asset name and byte version to every trial, including repeated controls. Unmatched stress records and duplicate simulation run IDs stop feedback intake. Errors, incomplete verdicts and simulator-side jitter leave success unknown. Feasibility requires a structured, independently sourced witness bound to the environment, registered asset version and complete task. An explicit infeasible environment is counted separately, and a failure with unknown feasibility retains unknown attribution.

The default cohort is `adaptive_stress`. Independently sampled, reserved trials can supply `cohort: "representative_held_out"` and a `condition` label. Their attempt-level success rates appear separately and never influence recipes. The caller establishes their sampling provenance. Baseline controls remain part of the stress batch. With no held-out records the corresponding report is empty. Known policy or controller changes are rejected; absent versions limit verification.

The screen compares success fractions across two halves of each observed feature after six distinct scorable layouts. All qualifying and strongly co-moving explanations remain visible. The planner uses the accumulated evidence to choose exploration, a bracket, a discrimination probe, fresh confirmation or diagnosis. Nominal controls occupy the first slot in each group of ten. Stress rates describe the tested conditions.

## Tests and sources

`python -m unittest discover -s adaptive/tests -v` runs the core tests and checks current fetched teammate refs. With OpenUSD installed it also reopens the generated assets. Integration tests use temporary directories and read Git objects without switching branches.

The implementation uses original code. WEDGE informs the minimum-coverage and outcome-contrast checks, GenManip informs the entity/role/relationship representation, and DrEureka informs model-proposed randomisation ranges constrained by empirical results. All three repository root licences are MIT. [WEDGE discovery](https://github.com/zhangyuejoslin/WEDGE/blob/main/weakness_discovery/discover.py) · [WEDGE gates](https://github.com/zhangyuejoslin/WEDGE/blob/main/weakness_discovery/gates.py) · [GenManip](https://github.com/InternRobotics/GenManip) · [DrEureka](https://github.com/eureka-research/DrEureka)

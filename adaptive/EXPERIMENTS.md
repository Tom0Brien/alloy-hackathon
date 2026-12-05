# Fixed-policy experiment design

Pass the same scene, task, adapter settings and policy revision to each round. Use a fresh output directory and seed. The original `python -m adaptive` CLI, stable scene formats, USD export, scenario bindings and content-based asset versions still apply. See [the capture runbook](FINAL_CAPTURE.md) for the owner command and [the bridge](BRIDGE.md) for the upstream formats.

## Running a round

From the experimental worktree, these PowerShell commands start a small local cooling experiment. The offline designer is a labelled test fallback. Use `--require-openai` in its place for a live structured design request.

```powershell
$py = (Resolve-Path 'adaptive/runs/venv/Scripts/python.exe').Path
& $py -m adaptive adaptive/examples/cooling.json adaptive/runs/cooling-r1 --offline --count 8 --seed 30 --policy-version test-policy
```

Once the evaluator has returned machine-readable results for that manifest, supply their paths to the next round.

```powershell
& $py -m adaptive adaptive/examples/cooling.json adaptive/runs/cooling-r2 --offline --count 8 --seed 31 --policy-version test-policy --previous adaptive/runs/cooling-r1/batch.json --feedback adaptive/runs/cooling-r1/results.json
```

The portable regression below supplies hypothetical outcomes, including the saved final capture's low-clearance case. It exercises exploration, bracketing, discrimination, fresh confirmation and diagnosis locally.

```powershell
& $py -B -m unittest adaptive.tests.test_evidence adaptive.tests.test_ledger adaptive.tests.test_experiments -v
```

## Decision rules

| Evidence | Next experiment |
| --- | --- |
| No feedback | Explore the model's proposed hypotheses. Reserve nominal controls and normally budget at least three varied slots per selected mechanism. Collinear edits share one direction. |
| Uniform success | Record the tested conditions. Prefer an untested direction or a gap within a permitted range. |
| Mixed outcomes | Screen features over at least six distinct scorable layouts. Use one success fraction per layout so repeated executions cannot dominate a contrast. Record both halves' rates, layout counts and attempt counts. |
| Competing features | Retain every median-split contrast above a 24 percentage-point gap, plus measurements with absolute Spearman rank correlation of at least 0.90 to a passing feature. Probe an alternative edit direction and report its realised ranges. A probe has no guaranteed nuisance-variable control. |
| Single exploratory association | Bracket adjacent opposite outcomes locally. The declaration can instead request a fresh comparison if the model suggests it and the budget permits both arms. |
| Confirmation | Before dispatch, freeze the feature, two disjoint bands, expected direction and minimum of two fresh layouts per band. A fresh contrast above 24 percentage points in that direction supplies support for that comparison. A substantial reversal is contradictory. Flat results, missing arms and insufficient fresh layouts are inconclusive. |
| Conflicting repeats | Preserve each attempt. A deliberate repeat can describe variability. Novel physical configurations are required for a fresh two-band confirmation. |
| Uniform failure | Diagnose nominal execution and independent feasibility. Probe nearer the baseline within declared bounds. A newly failing nominal with uniformly failing results can reopen diagnosis in a later round. |
| No executable contrast | Report the limitation and any useful alternative exploration. Export the realised count and unfilled budget when constraints prevent allocation. |

The constants in `evidence.py` are screening heuristics. A reliability estimate over the deployment population requires a separate frozen representative cohort. A model rationale is a hypothesis. Only bound results update observed counts. The planner executes planar translations, derived planar separations and editable scalar multipliers. An optional operating domain also enables [static obstacle enrichment](ENRICHMENT.md).

## Manifest contract

| Field | Meaning |
| --- | --- |
| `designer.input`, `designer.receipt` | A live request includes the scene, permissible capabilities, measured features, task, fixed evaluation scope, evidence sources, prior hypotheses and proposed experimental purpose. The receipt includes model advice. `experiment.model_purpose_accepted` records the evidence-gated decision. |
| `recipes[]` | Executable factor, range and rationale. `hypothesis_feature` identifies the proposed measurement or the intervention parameter. Deterministic supplements to an omitted factor carry `selection: planner`. |
| `experiment` | Purpose, rationale, selected hypotheses, relevant prior subject, requested and realised budget, limitations, and optional interval, contrast or confirmation declaration. |
| `hypothesis_ledger` | Version 1. `scope` binds scene, task, policy and controller mode. `hypotheses` stores mechanisms and statuses. `conditions` indexes primitive edits rounded to ten decimal places and retains attempts, witness records and source labels. `experiments` and `confirmations` retain prior designs and fresh comparisons. |
| `experimental_findings` | Accumulated findings for the scoped adaptive cohort. Confounded screens list all competing features. Status-only findings include counts and small-sample flags. |
| `findings`, `previous_condition_report` | The legacy projection exposes a single numeric contrast only when unambiguous, or the original all-failed count. The condition report describes this import and keeps adaptive and held-out attempts separate. |
| `environments[]` | Original IDs, changes, measured features and simulator bindings. `comparison_arm` identifies deliberate confirmation arms. Each simulator input still has its own realised asset. |

An old batch can start a ledger from its realised rows and supplied results. Keep controller revisions, held-out results and hypothetical feedback separate. Give every simulation attempt a stable run ID. Reimporting the same identified attempt leaves its count unchanged. Without run IDs, identical anonymous rows across imports cannot reliably distinguish a retry from replay. An unversioned first batch can be described, but accumulating evidence across rounds needs a fixed policy identifier.

## Independent feasibility evidence

The adapter accepts canonical rows and existing team summaries. Free-text evidence and controller failure reasons remain available for review. Explicit task timeouts count as unsuccessful task executions. Infrastructure errors and invalid generated environments are excluded from robot performance. Ambiguous generic timeouts remain unscored.

A reference-execution witness must supply the matching environment ID, registered asset version and task, an identified independent source, complete-task scope, a distinct completed successful reference run, and an attestation of equivalent setup. Equivalence includes the embodiment, gripper, goal and contact rules. A different reference policy can execute the same task. For independently established infeasibility, use a named necessary constraint, the same binding and scope, and a measured or analytic violation. Supply `kind=necessary_constraint`, `constraint_id`, `method=measurement` or `analytic_bound`, `violated=true`, finite numeric `value` and `bound`, their common `unit`, and `required_relation` of `<=` or `>=`. The adapter checks the inequality. The evidence producer is responsible for attesting independence and the underlying measurement.

```json
{
  "kind": "reference_execution",
  "independent": true,
  "source": "reference evaluator",
  "scope": "complete_task",
  "environment_id": "<bound environment ID>",
  "scene_version": "<registered asset version>",
  "task": "<exact manifest task>",
  "equivalent_setup": true,
  "run_id": "<distinct reference execution ID>",
  "status": "completed",
  "success": true
}
```

Put this object or a list of witnesses in `feasibility_evidence`. Successful task execution remains visible when witnesses conflict. The pinned Franka planner's IK, route checks and unreachable labels supply no independent complete-task witness. Without such a witness, an unsuccessful task has unknown attribution.

# Static obstacle enrichment pilot

The final-capture pilot contains one nominal and two independently realised variations. It uses the actual registered capture, the compact Franka evaluation task, a labelled offline design and seed 18. Its two variations each add one static collision box. The recorded deployment target is `23e5790b3c52091ec9da6defdf7dfbb07686ab05`. Machine-readable simulation outcomes are pending.

## Simulation owner handoff

Extract `p1-enriched-owner.zip` into a new directory. Run these PowerShell commands **from the extracted root**, in the owner's Python environment with OpenUSD and the Antioch SDK. Set `ANTIOCH_PIPELINE_ROOT` to the owner's configured clean Git checkout of the pinned revision. The archive's local preflight needs only the matching team pipeline and OpenUSD. The dispatch additionally needs the matching deployed scenarios, owner credentials and explicit approval.

```powershell
$team = (Resolve-Path $env:ANTIOCH_PIPELINE_ROOT).Path
$rev = '23e5790b3c52091ec9da6defdf7dfbb07686ab05'
if ((git -C $team rev-parse HEAD) -ne $rev) { throw 'Controller checkout differs from the pilot binding' }
$batch = (Resolve-Path 'pilot/batch.json').Path
$results = Join-Path (Get-Location) 'owner-results'
python -m adaptive.examples.antioch_pilot $batch --pipeline-root $team --pilot-three
```

After owner approval, execute or reuse the bound nominal control. Inspect its gate, initial layout and task outcome before interpreting the two variations. Then execute the two variants using the same results folder. An existing verified nominal summary for the identical ID, asset version and controller can be placed in that folder.

```powershell
python -m adaptive.examples.antioch_pilot $batch --pipeline-root $team --results-dir $results --baseline-only --dispatch
python -m adaptive.examples.antioch_pilot $batch --pipeline-root $team --results-dir $results --pilot-three --dispatch
```

Return `owner-results/*.json`. The runner publishes each standalone USDA by its manifest content hash, checks the scene and calls the owner's existing evaluator with zero XY jitter. The enriched runs must report the added name in both the gate and controller clutter lists. The contact metric is the controller's hand/fingertip/can versus clutter-box proxy. In the inspected web wrapper the dispatch path rebuilds from a JSON spec. Use the bound USDA runner for this capture.

## Live discovery and follow-up

From the **experimental worktree**, in the terminal with the private OpenAI environment variable, run the following. The local pinned pipeline snapshot was extracted under `adaptive/runs/p1-integration/pinned`. A fresh checkout can point `$team` to the simulation owner's pinned checkout. Select a new output directory for each run.

```powershell
$py = (Resolve-Path 'adaptive/runs/venv/Scripts/python.exe').Path
$team = (Resolve-Path 'adaptive/runs/p1-integration/pinned').Path
$scene = (Get-ChildItem 'adaptive/runs/baseline-115f6a9/input' -Filter '*.usda').FullName
$root = 'adaptive/runs/p1-integration'
$opts = @('--team-spec', "$team/pipeline/spec.py", '--sidecar', 'adaptive/examples/final-capture.ingest.json', '--robot', 'compact_franka', '--task', 'Place the designated target in the goal without contacting protected clutter.', '--policy-version', '23e5790b3c52091ec9da6defdf7dfbb07686ab05', '--enrichment-domain', 'adaptive/examples/final-capture.enrichment.json', '--count', '3', '--max-factors', '1')
& $py -m adaptive $scene "$root/live-enriched" @opts --enrichment-only --seed 18 --require-openai
& $py -m adaptive.examples.antioch_pilot "$root/live-enriched/batch.json" --pipeline-root $team --pilot-three
```

For a subsequent experiment, set `$previous` to the manifest actually simulated. This example consumes results from the included offline pilot after the owner returns them. Copy its result JSON files into the indicated directory. The next design can choose among perturbation, reconfiguration and enrichment. Append `--enrichment-only` to request a structural follow-up specifically.

```powershell
$previous = "$root/pilot/batch.json"
$files = @(Get-ChildItem "$root/owner-results/*.json" -File | ForEach-Object FullName)
& $py -m adaptive $scene "$root/followup" @opts --seed 19 --previous $previous --feedback @files --require-openai
```

The archive also includes the original capture, sidecar, domain and generator. To generate from its extracted root, use the owner's Python, `$scene = (Get-ChildItem input -Filter '*.usda').FullName`, `$team = (Resolve-Path $env:ANTIOCH_PIPELINE_ROOT).Path`, and a new local output path. The remaining flags are identical.

## Operation and evidence

`add_obstacle` introduces a level, axis-aligned, static box on an authorised support. The domain supplies a catalog of design dimensions and their provenance, allowed support, anchor roles, radius bounds in metres, clearance, maximum count and optional rectangular subregion. The final pilot catalog permits one block and sets a 5 mm nominal separation margin. Its 32 × 32 × 40 mm and 35 × 40 × 80 mm alternatives are designed simulation props. They are not reconstructed measurements. The native fixture demonstrates two sequential additions in a maintenance passage.

The structured designer chooses a catalog entry, reference, count, distance subrange, measurable hypothesis and rationale. The supported factor ID encodes the discrete choices. A control retains the original target set. The reference distance governs sampling. The separately recorded `enrichment/reference_gap_m` is the minimum horizontal bounding-box gap from the inserted boxes to their anchor. Azimuth can change with distance. A radius comparison alone cannot isolate a cause.

| Available evidence | Placement objective |
| --- | --- |
| Scene and task | Explore around an authorised semantic reference. The recipe identifies its `task_relative_proxy`. |
| Scoped measured outcomes | The planner links the proposed insertion to measured features, competing explanations, environment IDs and outcome counts where they concern the same entity. A structural extension starts a new comparison. Uniform failure keeps priority on diagnosis. |
| Verified successful nominal trajectory | An optional hand-sample region requires the box to contain a measured hand position at its recorded XYZ. The first recorded hand point is excluded. This tests an opportunity for interference while allowing alternative execution. |

For measured-path placement, provide the owner's original `trajectory.json` and a sibling binding JSON. The binding contains `run_id`, `environment_id`, `scene_asset`, `scene_version`, `policy_version`, exact `task`, `frame: "registered_scene_z_up_m"` and the SHA-256 of the artifact. Append `--reference-trajectory PATH/TO/binding.json` to the follow-up command alongside the corresponding successful owner result. Intake checks a nominal zero-jitter execution with a verified layout, the frame, asset, run, controller, artifact hash, monotone sample times and actual hand coordinates. The measured support bounds and robot mount must agree with the registered scene. Up to 192 measured samples within the authorised support heights are retained. When none are usable, the manifest explains the limitation. Proxy recipes remain labelled as proxies. No actual successful trajectory was supplied for the bundled pilot.

## Placement, output and limits

Placement tries up to 48 seeded azimuths per box per requested radius. It checks the complete footprint against the rectangle or ellipse, the permitted subregion, and the box's height interval against conservative registered world bounds. Each accepted box immediately occupies space for subsequent placements. The complete scene is validated through the current adapter. An export verifies the visible cube, enabled collider, static ancestry and world bounds against the team's `Block`. The contact geometry uses the same USD primitive as the visual geometry. No friction or mass measurement is assigned to a static block.

The manifest adds `enrichment_domain_version`, `recipes[].placement_evidence`, optional `placement_candidates`, `environments[].enrichment_validation` and realised edits with `field: "add_obstacle"`. The entity ID names a stable experimental slot. Its environment ID identifies the specific placement. The existing simulator fields, target workload, fixed policy, evidence ledger and feedback separation still apply. The JSON export appends `clutter[]`. The capture exporter adds only new boxes to a copy of the original registered USD. The actual output count and rejection reasons distinguish exhausted placement, operating-domain restrictions and simulator compatibility. Robot-specific limits in the team's SceneSpec restrict execution eligibility. Independent task feasibility and robot outcome remain unknown until evidence arrives.

Current support covers registered SceneSpec/captured USD and native semantic JSON with explicit spatial bounds. The supported operation adds protected clutter on the registered support. Floor-navigation obstacles, arbitrary meshes, dynamically movable additions, stacking, newly added targets, uncertain reconstructed geometry and unsampled swept volumes are outside this pilot. Unknown support geometry fails closed. A static scene check cannot verify the complete initial articulated robot volume or successful manipulation.

The implementation uses original code and the team's existing USD block builder. Policy-scoped hypotheses and mapping a relevant feature to a permitted intervention follow WEDGE. Actual reference-path interference follows RoboPRO. Reference-relative sampling, whole-object containment and sequential occupancy updates follow RoboCasa. [WEDGE method](https://arxiv.org/html/2610.19420v1) · [RoboPRO method](https://arxiv.org/html/2611.26971v1) · [RoboCasa placement samplers](https://github.com/robocasa/robocasa/blob/main/robocasa/utils/placement_samplers.py)

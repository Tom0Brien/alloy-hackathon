# Capture to Antioch pilot

The reviewed capture exporter is `origin/feature/scene-variations` at `2cba51c20c630bd92af413f74203a02f9e19b4eb`. The reviewed evaluator is `origin/pipeline/simple-desk-eval` at `23e5790b3c52091ec9da6defdf7dfbb07686ab05`. A fixed-policy experiment uses the same deployed revision throughout both batches. Fetch current refs before preparing a new experiment.

## Available inputs

| Input | Contents and origin |
| --- | --- |
| Capture branch `examples/workspace.usda` | Prototype with a desk, laptop base and screen. The pipeline's `captures/workspace_proto/workspace.usda` has the same text after newline normalization. Its adjacent `workspace.ingest.json` supplies measured-frame registration or scenario settings, including desk height, three extra targets, robot mount and bin. The source describes neither measured target positions nor target masses. |
| Browser download `detected-workspace.usda` | Final reviewed scene emitted by `capture/objects.js`. The completed exporter is committed. The final scan file was unavailable at this checkpoint. Request the downloaded file and any relative assets from the reconstruction owner. |
| Saved JSON body returned by `POST /api/objects` | Alternative input for the same exporter. Fields include desk dimensions, shape, named objects, centimetre dimensions and poses, yaw/tilt in degrees, optional hinge and named fixed/hinged attachments. Save the **response** including review status. The request contains images rather than scene geometry. |
| Pipeline branch `captures/dummy_office/office.usda` | Owner-authored synthetic scene with a rotated desk, four targets, clutter, floor obstacles, role labels, confidence and scale evidence. Select `--robot compact_franka` to use the owner's mobile scenario. Works without a sidecar. |

The browser writes Z-up metres, a corner-origin desk at top Z=0, scaled box/cylinder colliders and optional `Assembly_*` groups. Prim names retain an index and sanitized detector label. Attachment relationships and hinge transforms survive on retained geometry. The browser USD omits the JSON visual review, calibrated floor height, task objective, per-object confidence, mass, friction and reliable task-role annotations. JSON `accepted` describes visual review. Target feasibility remains unknown unless independently established.

For a new browser export, supply measured `desk_height` in metres in an adjacent `detected-workspace.ingest.json` when floor registration is absent. Supply `roles` keyed by exact prim path when labels are ambiguous, especially additional desk-like parts. Mark actual movable targets by path to use their reconstructed coordinates. Only supply `targets` for intentional additions. Select the owner's robot, task and goal placement if defaults do not express the experiment. The owner's loader places a default mount and goal if omitted. The current scenarios support pedestal/mobile Franka. SO-101 needs its own owner-provided scenario and policy binding.

Ingest centres the support, aligns its edges and registers the floor. It retains capture geometry under `/Scene/Capture`, creates rigid cylinder proxies for targets, and adds a task bin, robot binding and sometimes legs. Captured goals are replaced. Upright cylinder dimensions now come from the source attributes and scale. Mass can be an owner simulation default. Review the `capture.objects`, `capture.cans[].from`, `capture.frame`, `capture.scale_check` and warnings in the manifest. The adaptor refuses an articulated target that the owner would detach. Preflight requires a self-contained USD suitable for single-file asset upload.

## Generate and verify

Run from the generator repository root in PowerShell with a Python 3.12 interpreter containing OpenUSD. This workspace already has the following interpreter and cached bindings. The existing OpenAI key in this terminal is read from the process environment.

```powershell
$py = "$env:APPDATA\uv\python\cpython-3.12-windows-x86_64-none\python.exe"
$env:PYTHONPATH = "$env:TEMP\alloy-usd-test-1796434307335"
$w = 'adaptive/runs/bridge-02'
$team = "$w/downstream"
$revision = '23e5790b3c52091ec9da6defdf7dfbb07686ab05'
$common = @('--team-spec', "$team/pipeline/spec.py", '--task', 'Clear all targets into the bin without laptop contact', '--count', '8', '--max-factors', '1', '--policy-version', $revision)
$capture = "$w/upstream/examples/workspace.usda"
$side = "$team/captures/workspace_proto/workspace.ingest.json"
$pilot = "$w/live-prototype"
& $py -m adaptive $capture $pilot @common --sidecar $side --seed 18 --require-openai
& $py -m adaptive.examples.antioch_pilot "$pilot/batch.json" --pipeline-root $team
```

With the final browser file and its own sidecar in Downloads, use these assignments in the same terminal and run the last two commands again. Each generation needs a new output directory.

```powershell
$capture = "$env:USERPROFILE/Downloads/detected-workspace.usda"
$side = "$env:USERPROFILE/Downloads/detected-workspace.ingest.json"
$pilot = "$w/live-final-capture"
& $py -m adaptive $capture $pilot @common --sidecar $side --seed 18 --require-openai
& $py -m adaptive.examples.antioch_pilot "$pilot/batch.json" --pipeline-root $team
```

For detector JSON, use the same-generation `capture/objects.js`. This path runs the actual upstream exporter locally, then the same ingest and QA. Node is only needed on this input path. A matching adjacent sidecar is picked up automatically.

```powershell
& $py -m adaptive "$env:USERPROFILE/Downloads/detected-workspace.json" "$w/live-detector" @common --capture-exporter "$w/upstream/capture/objects.js" --node 'C:/Program Files/RStudio/resources/app/bin/node/node.exe' --seed 18 --require-openai
```

On another workstation use `python` from its OpenUSD environment and `node` on PATH. To recreate the two source folders from current fetched refs, choose a fresh `$w` and run the following. Use the reviewed revision for replay, and update the policy revision when testing a newer branch.

```powershell
git fetch origin --prune
New-Item -ItemType Directory $w -ErrorAction Stop
git archive -o "$w/upstream.zip" origin/feature/scene-variations
git archive -o "$w/downstream.zip" origin/pipeline/simple-desk-eval
Expand-Archive "$w/upstream.zip" "$w/upstream"
Expand-Archive "$w/downstream.zip" "$w/downstream"
$revision = git rev-parse origin/pipeline/simple-desk-eval
```

For strict live discovery, `batch.json` records the structured model input in `designer.input`, the returned recipe and a completion receipt. Inputs include the task, semantic entities, supported primitive and pairwise operations and limits, baseline features, normalized object bounds, source roles and confidence, source-to-target mapping, frame, scale evidence, warnings and prior aggregate observations. The detector JSON path includes review status and text. Images and previews are omitted. The prepared pilot uses the deterministic offline designer.

## Simulation owner

Extract `owner-handoff.zip`. It contains `pilot/batch.json`, eight paired `<environment_id>.json` and `.usda` files, and the standalone helper. Use the generated USDA directly. Rebuilding from the SceneSpec alone loses captured geometry. From the extracted folder, in the owner's Antioch/OpenUSD environment with the reviewed checkout at `../pipeline-checkout`, run:

```powershell
python ./antioch_pilot.py ./pilot/batch.json --pipeline-root ../pipeline-checkout
# Owner only, after confirming the deployed scenarios and budget for this revision
python ./antioch_pilot.py ./pilot/batch.json --pipeline-root ../pipeline-checkout --dispatch
```

The second command registers each asset at its own byte-derived version, runs `scene_check` and calls the team's evaluator on passing scenes. Budget eight checks and up to eight robot runs. The fixed settings use one seed, zero additional XY jitter and the `spread` drop pattern. Success requires clearing all targets and meeting contact/route checks. A scene check measures initial stability and placement. Robot reachability requires independent evidence. The helper verifies the local checkout revision during dispatch. The owner must verify that the same scenario implementation is deployed.

Return `pilot/results/<environment_id>.json` containing the environment ID, scene asset/version, fixed policy revision, run ID and measured outcomes. Use the matching input, sidecar, task and initial directory from generation. For the packaged pilot use `$pilot="$w/pilot"` and the prototype input/sidecar. For a live-generated pilot use its own directory. Then:

```powershell
$results = @(Get-ChildItem "$pilot/results/*.json" | ForEach-Object FullName)
& $py -m adaptive $capture "$w/targeted" @common --sidecar $side --seed 19 --previous "$pilot/batch.json" --feedback @results --require-openai
```

The follow-up manifest contains matched result counts, outcome attribution, condition-specific success rates, findings and the new sampling distribution. The held-out cohort has its own report. Until actual pilot summaries arrive, a robot success rate or an adaptive failure-discovery advantage cannot be estimated from this handoff.

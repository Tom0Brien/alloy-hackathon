# Fixed-policy capture pilot

The [current handoff](BRIDGE.md) includes the latest tested simulator revision and ready-to-run archive. The example below documents the earlier prototype experiment and the matched-budget comparison.

Run the commands from the generator checkout in PowerShell with Python 3.12. Use the pipeline owner's configured Python environment for dispatch. Local generation and preflight use OpenUSD. Only the explicit owner dispatch command requests Antioch compute.

## 1. Prepare eight environments locally

Point `$team` at a trusted, current checkout of `pipeline/simple-desk-eval`. The prototype's adjacent `workspace.ingest.json` supplies floor registration, three targets, a pedestal mount and a bin. For another capture, supply its own metadata with `--sidecar PATH`. The teammate's ingest reader accepts USD, USDA, USDC and USDZ. Review its warnings and scale evidence in the manifest.

```powershell
$team = (Resolve-Path ../pipeline-checkout).Path
$capture = Join-Path $team 'captures/workspace_proto/workspace.usda'
$spec = Join-Path $team 'pipeline/spec.py'
$revision = git -C $team rev-parse HEAD
$pilot = 'adaptive/runs/live-initial'
$common = @('--team-spec', $spec, '--task', 'Clear all targets into the bin without laptop contact', '--max-factors', '1', '--count', '8', '--policy-version', $revision)
$env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'OpenAI API key' -AsSecureString)).Password
python -m adaptive $capture $pilot @common --seed 18 --require-openai
python -m adaptive.examples.antioch_pilot "$pilot/batch.json" --pipeline-root $team
```

The live designer sends one strict JSON Schema request. The factor enum comes from the supplied scene's editable entities and operations. The model chooses a factor, range and task-specific rationale. Python verifies the bounds before sampling. Check `designer.source`, `designer.model` and `recipes` in the manifest. `--require-openai` fails on missing credentials, refusal, transport failure or invalid recipes. `--offline` exercises the same generation and handoff locally.

To exercise live discovery for a structurally different task, use the cooling fixture. Its entities have editable thermal load and airflow, with no positions, desktop or robot.

```powershell
python -m adaptive adaptive/examples/cooling.json adaptive/runs/live-cooling --require-openai --max-factors 1 --count 8
```

## 2. Owner execution and results

Transfer the whole batch directory to the owner. Each ID has a JSON spec, the exact simulation-ready USDA and a manifest binding the asset name to its byte hash. Use the provided USDA for capture trials. Rebuilding only the JSON produces the pipeline's block approximation of the capture. The checked-out controller revision must equal the manifest's policy version. The helper checks the geometry files locally before sending work. The prepared reference batch uses revision `92b3027901e61ff4a56642fedd543fe06e4e231e`.

The prepared handoff archive also contains a standalone copy of the helper. From its extracted directory, run `python ./antioch_pilot.py ./pilot/batch.json --pipeline-root ../pipeline-checkout` for local verification. Append `--dispatch` only for the owner-approved experiment.

After the Antioch owner approves the budget, the owner runs:

```powershell
python -m adaptive.examples.antioch_pilot "$pilot/batch.json" --pipeline-root $team --dispatch
```

For eight layouts this requests eight robot-free scene checks and up to eight robot trials. The wrapper uses the team's scenario selection, one seed per layout, zero additional jitter and the fixed `spread` controller setting. Results go in `$pilot/results/<environment_id>.json` and retain run IDs, precheck evidence and policy revision. A passing scene check establishes scene validity only. On an interrupted dispatch, inspect Antioch history before retrying an environment whose local result file is missing.

## 3. Incorporate feedback and compare

Return the results directory to the generator. The next command joins the records, reports outcomes and generates the follow-up. Use a new output directory per batch.

```powershell
$results = @(Get-ChildItem "$pilot/results/*.json" | ForEach-Object FullName)
$adaptive = 'adaptive/runs/live-targeted'
$random = 'adaptive/runs/live-random'
python -m adaptive $capture $adaptive @common --seed 19 --require-openai --previous "$pilot/batch.json" --feedback @results
python -m adaptive $capture $random @common --seed 19 --reuse-design "$pilot/batch.json"
```

The comparison arm freezes the initial design and samples uniformly inside its original range. Both follow-ups share the seed, policy, baseline-control frequency and eight-attempt budget. The owner runs the same dispatch command for each approved arm. After the two sets of summaries arrive:

```powershell
$a = @(Get-ChildItem "$adaptive/results/*.json" | ForEach-Object FullName)
$r = @(Get-ChildItem "$random/results/*.json" | ForEach-Object FullName)
python -m adaptive.compare "$adaptive/batch.json" "$random/batch.json" --adaptive-results @a --random-results @r
```

Reported validity is accepted layouts divided by geometry-checked candidates. Throughput measures local sampling and QA, excluding design, export and simulator time. Failure discovery is observed task failures per budgeted attempt. The report also gives eligible counts, condition-specific success rates, attribution and findings. A policy exception, scene-check crash or invalid layout supplies no task-failure evidence. For a confirmed feasible or infeasible label, supply the downstream `feasibility` value and `feasibility_evidence` reference. Preserve the original feasibility check or control trace. Keep any independently sampled held-out cohort explicitly labelled.

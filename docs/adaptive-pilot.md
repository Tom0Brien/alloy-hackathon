# Adaptive scene variations

`adaptive/` generates layout variations of a captured scene, preflights them, and runs them through this
repo's pipeline on Antioch. Its results feed back into the next batch, aiming at layouts that break the robot.
It was integrated from the generator at revision `115f6a9` (see `captures/final-capture/` for the real capture
it was developed on). The handoff notes from its author follow the quick start.

## Running from this repo (Linux/macOS)

```bash
# 1. Generate a batch (OpenAI designer if OPENAI_API_KEY is set or in .env; --offline for the deterministic fallback)
uv run python -m adaptive captures/final-capture/scene.usda runs/final-capture-01 \
    --team-spec pipeline/spec.py --sidecar captures/final-capture/scene.ingest.json --robot compact_franka \
    --task "Place the designated target in the goal without contacting protected clutter." \
    --policy-version "$(git rev-parse HEAD)" --count 8 --max-factors 1 --seed 18 --require-openai

# 2. Preflight (local only: hashes, roles, robot binding, target poses and physics)
uv run python -m adaptive.examples.antioch_pilot runs/final-capture-01/batch.json --pipeline-root . --baseline-only

# 3. Dispatch on Antioch (owner approval; the checkout must be clean and at --policy-version)
uv run python -m adaptive.examples.antioch_pilot runs/final-capture-01/batch.json --pipeline-root . \
    --baseline-only --results-dir runs/owner-results --dispatch
```

Then `--pilot-three` (control plus both extremes of one factor), then no subset flag (all eight), as described
below. Feed `runs/owner-results/*.json` back with `--previous <batch.json> --feedback ...`.

The runner only dispatches from a **clean checkout at exactly the batch's `policy_version`**. To run a batch
recorded against an older commit, use a separate worktree, with the Antioch project file copied in:

```bash
git worktree add --detach ../pipeline-checkout-<rev> <rev> && cp antioch.yaml ../pipeline-checkout-<rev>/
uv run python -m adaptive.examples.antioch_pilot <batch.json> --pipeline-root ../pipeline-checkout-<rev> --dispatch ...
```

**Antioch SDK resend conflicts.** The SDK sometimes resends a robot-run submission the platform already
admitted. The platform refuses the resend (`Conflict: ... idempotency key '<invocation>:scenario:0' belongs to
another scenario submission`) while the admitted run carries on. In the final-capture pilots this hit 3 of 6
robot submissions. From this commit on, `pipeline.__main__.evaluate()` and `scene_check()` re-attach to the
admitted invocation instead of crashing, after checking it is the same scenario, scene asset and version. They
mark the summary `reattached`. For a batch pinned to an older commit, dispatch through the wrapper, which adds
the same behaviour around that commit's `evaluate()` without changing the runner:

```bash
uv run python adaptive/examples/resilient_dispatch.py <batch.json> --pipeline-root ../pipeline-checkout-<rev> \
    [--pilot-three] --results-dir <dir> --dispatch
```

Prefer generating new batches against the current commit. Commits before `ceb0198` have a `scene_check` that
can stall ~5 min in image capture on a fresh session; the robot scenarios are unchanged since `23e5790`.

`tests/test_adaptive_integration.py` runs the generator offline and the preflight against this checkout, so
pipeline changes that would break the generator fail the test suite. The generator's own tests are kept
upstream.

---

## Final reconstructed desk pilot

The capture is `detected-workspace-3-corrected (2).usda` (SHA-256 `21eeb2308331e325664161b3a539d6f73383a6df3df28534d909ddeee65c020f`). The byte hash identifies the actual input. The export does not record the Git revision of its producer. The reviewed exporter is `feature/scene-variations@5fdba6e`. The fixed simulation implementation for this experiment is `pipeline/simple-desk-eval@23e5790b3c52091ec9da6defdf7dfbb07686ab05`.

## Provisional task agreed for the pilot

Use the compact mobile Franka, the team's default floor bin and an empty-can assumption. Keep the robot, goal, mouse, laptop and table fixed across the batch. The reconstruction contains no surrounding floor scan, robot, goal or measured mass. Floor space outside the capture is the evaluator's open-floor assumption. The baseline run must establish whether this controller can complete the nominal task.

The input is a Z-up metre stage rooted at `/Workspace`. These paths are relative to that root.

| Prim | Verified source geometry in capture metres |
| --- | --- |
| `Assembly_0/Desktop` | Cylinder, diameter 0.60, thickness 0.03, centre (0.30, 0.30, −0.015). |
| `Assembly_0/Object_3_Pedestal1` | Fixed to Desktop, cylinder, diameter 0.13, height 0.65; bottom Z = −0.68. |
| `Object_1_RedBull_Can1` | Upright target, centre (0.49, 0.36, 0.065), detected diameter 0.070, height 0.130. |
| `Object_2_Wireless_Mouse1` | Protected box, centre (0.08, 0.34, 0.02), dimensions (0.07, 0.11, 0.04), yaw 8°. |
| `Assembly_4/Object_4_Laptop1_base` | Protected box, centre (0.29, 0.36, 0.01), dimensions (0.30, 0.22, 0.02), yaw 180°. |
| `Assembly_4/Object_5_Laptop1_screen` | Protected hinged box (0.30, 0.01, 0.20), hinge translation (0.29, 0.25483, 0.02129), yaw 180°, local X rotation **−15°**, plus the authored hinge offset. |

All six geometry prims carry collision APIs and none carries a rigid-body API in the raw capture. The sidecar supplies configurable roles and a hash-bound correction. The adapter changes only the target diameter in a temporary stage before ingest. The owner loader replaces the target with a dynamic cylinder at `/Scene/Cans/Can_0`. The applied mass is 0.015 kg, an assumed empty can. The 53 mm diameter agrees with the manufacturer's 250 ml slim format; the instance was not independently measured. Retain its observed 130 mm height. [Orora slim can specification](https://www.ororabeverage.com/products/cans/slim-can-250ml)

The scene frame transform is (x − 0.30, y − 0.30, z + 0.68). Height comes from the reconstructed pedestal. The adapter preserves its fixed relationship, the screen hinge and the actual circular visual/collider. It omits the extra legs that downstream ingest otherwise adds beneath a raised desktop. The local check verifies the full target footprint against the circle and conservatively checks protected object footprints. The controller uses the desk bounding rectangle for approach and base clearance.

Corrected baseline horizontal distances from the **can surface** to the projected object geometry are 0.02350 m (laptop base), 0.08561 m (screen) and 0.34729 m (rotated mouse). The can clears the circular edge by 0.07425 m. These static distances do not measure trajectory clearance. The local readback ran the owner's scene discovery and planar route routines on three USDs under `/World/Scene`. Both route legs returned a path for all three. No robot executed during that check.

The default robot base starts at (−1.20, −1.00, 0), yaw 0. The default floor bin centre is (0.90, −0.75) in the scene frame; inner dimensions 0.30 × 0.30 m, wall height 0.30 m. The actual USD goal volume spans (0.72902, −0.92098, 0) to (1.07098, −0.57902, 0.31). The pedestal Franka's default tabletop bin search failed on this capture. A new workcell can supply `robot.type`, `robot.start` and `bin` in a copy of the ingest sidecar; sidecar XY values are in the **capture** frame. Start a separate experiment after changing these settings.

The deployed scenario must be `clear_desk_mobile` at the recorded revision. It reads privileged USD roles, rigid-body poses and joint state. It commands the two Panda fingers from 0.04 m open per finger to 0 closed. Success requires the target centre inside the measured goal volume, the route and base-clearance checks, no protected clutter contact by the hand/can bounding-box proxy, and execution without exceptions. The cameras produce evidence. A successful scene check establishes initial validity. A failed grasp or an IK error labelled “unreachable” leaves task feasibility unknown.

## Local generation

Run these commands from the generator checkout in the PowerShell terminal holding the OpenAI key. Local OpenUSD and the simulation snapshot are already available here.

```powershell
$py = "$env:APPDATA\uv\python\cpython-3.12-windows-x86_64-none\python.exe"
$env:PYTHONPATH = "$env:TEMP\alloy-usd-test-1796434307335"
$w = 'adaptive/runs/final-capture-01'
$team = "$w/simulation"
$pilot = "$w/live"
$capture = "$env:USERPROFILE/Downloads/detected-workspace-3-corrected (2).usda"
$side = 'adaptive/examples/final-capture.ingest.json'
$common = @('--team-spec', "$team/pipeline/spec.py", '--sidecar', $side, '--robot', 'compact_franka', '--task', 'Place the designated target in the goal without contacting protected clutter.', '--policy-version', '23e5790b3c52091ec9da6defdf7dfbb07686ab05', '--count', '8', '--max-factors', '1')
& $py -m adaptive $capture $pilot @common --seed 18 --require-openai
& $py -m adaptive.examples.antioch_pilot "$pilot/batch.json" --pipeline-root $team --pilot-three
```

The eight layouts share one AI design. The first three executions use the nominal control and the two distinct realised parameter extrema. This lets the owner run the remaining five against the same initial manifest. Every generation writes a fresh directory. If `live/batch.json` already exists, preflight it directly.

The preparation ZIP includes the original USD, the matching sidecar, this module and diagnostic JSON. To run from its extracted root on another workstation, use the same commands with `$py='python'` in an OpenUSD environment, `$team` set to the owner's actual pipeline checkout, `$capture='input/detected-workspace-3-corrected (2).usda'`, `$w='runs'`, and `$pilot="$w/live"`. Set these variables **before** constructing `$common`. The diagnostic results are labelled separately from live designs.

## Simulation owner and feedback

The ZIP contains a simulation-ready, unmodified nominal control at `control/batch.json`. It needs no model selection. Its ID is `env-eedf52b03f228615e4d888ef` and its published USD version is `sha-b6e6b050bc04`. All eight possible factor choices produced the same slot-zero identity in local checks. Use one shared result folder for this control and the subsequent live batch. From the extracted ZIP, the owner can start immediately after approval:

```powershell
$team = (Resolve-Path '../pipeline-checkout').Path
$resultsFolder = Join-Path (Get-Location) 'owner-results'
python -m adaptive.examples.antioch_pilot ./control/batch.json --pipeline-root $team --baseline-only
python -m adaptive.examples.antioch_pilot ./control/batch.json --pipeline-root $team --baseline-only --results-dir $resultsFolder --dispatch
```

Use the generator checkout or the extracted module with access to the same batch folder. On separate machines transfer the entire live folder once, or point both processes at a shared directory. Set `$team` to the configured, clean simulation Git checkout, and verify that the matching cloud scenarios are deployed. After explicit owner approval:

```powershell
python -m adaptive.examples.antioch_pilot "$pilot/batch.json" --pipeline-root $team --baseline-only --results-dir $resultsFolder --dispatch
```

Inspect the control's `scene_check`, `runs[].layout_check`, `runs[].results` and replay before interpreting adverse trials. If it fails, retain that result and investigate the nominal task first. A measured failure still exercises the integration. Once the owner proceeds, the first command below reuses the baseline summary and runs the two variations. The second reuses those three results and expands to the eight planned layouts.

```powershell
python -m adaptive.examples.antioch_pilot "$pilot/batch.json" --pipeline-root $team --pilot-three --results-dir $resultsFolder --dispatch
python -m adaptive.examples.antioch_pilot "$pilot/batch.json" --pipeline-root $team --results-dir $resultsFolder --dispatch
```

Each new layout uses one `scene_check` and at most one robot run, seed 1, spread drop pattern, zero additional XY jitter. Completed new summaries carry measured starting positions and a layout comparison with a 2 mm three-dimensional tolerance. Missing/mismatched measurements are unscored. Interrupted jobs without a local summary need reconciliation against the invocation history before retrying.

Back in the generator terminal, retain the same `$capture`, `$common` and initial `$pilot`. Use the actual owner summaries:

```powershell
$results = @(Get-ChildItem "$resultsFolder/*.json" | ForEach-Object FullName)
& $py -m adaptive $capture "$w/followup" @common --seed 19 --previous "$pilot/batch.json" --feedback @results --require-openai
```

The three-run smoke test gives only two varied observations. Existing weakness discovery needs at least six scored, non-control environments of the same factor. With all eight runs there can be seven. If outcomes provide no contrast, report that result. Claim feedback-driven targeting only when a matched finding explains a changed range, weight or focus; a new seed or a different model suggestion alone is insufficient.

## Frontend file contract

| UI data | File and JSON field |
| --- | --- |
| Raw capture and provenance | Original `.usda`; geometry report `geometry.json` in the preparation ZIP. Manifest `capture.inputs.scene.sha256`, `capture.objects[]` (source prim paths, roles, class, frame-normalised bounds, optional confidence), `capture.frame`, `capture.warnings`, `capture.calibration`. |
| Task and AI design | `live/batch.json` → `task`, `policy_version`, `capabilities`, `designer.source`, `designer.model`, `designer.input`, `designer.receipt`, `recipes[].factor/range/rationale/op`. Live source is `OpenAI`. |
| Realised layout | `environments[].environment_id/factor/parameter/changes/features/scene_asset/scene_version`. Null factor identifies a control. Retrieve sibling `<environment_id>.json` (registered spec) and `<environment_id>.usda` (exact geometry). |
| Local QA | `generation.valid/geometry_rejected/valid_fraction`, `rejections`, `rejected_endpoints`, `sampling`. A published layout passed local QA. An absent result file means execution is pending or unavailable. |
| Simulation evidence | `owner-results/<environment_id>.json` (or `live/results/` with the helper's default) → environment ID, asset/version, policy version, `scene_check.run_id/outcome/results`, `runs[].run_id/outcome/layout_check/results`. Per-target evidence lives in `runs[].results.cans[]`. A failed scene gate can return top-level `status` and `success:null` without `runs`. |
| Outcomes and attribution | Use `normalise_feedback`, `join_team_results` and `summarise` for live display. Preserve unscored and unknown. A robot-failure-on-feasible or infeasible label requires independent `feasibility_evidence`. |
| Next recipes | `followup/batch.json` → `feedback` (join audit), `findings`, `previous_condition_report` (previous batch), and `recipes[]` (new batch, optional `focus`, `weight`). `adaptive_stress` and `representative_held_out` are separate cohorts. |

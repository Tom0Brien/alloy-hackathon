# Existing clutter mobility in the experimental worktree

The published fallback is `5e946b20c490e9d356b8f3b6d36a26b81fa8e868`. The compact Franka pilot binds controller `23e5790b3c52091ec9da6defdf7dfbb07686ab05`. Its protected-clutter rule applies during robot execution. A separate operating-domain grant on the capture sidecar authorises a pre-episode placement change. The object keeps its task role, collider, geometry and name. The target count stays fixed.

## Where V3's restriction came from

| Layer | Finding |
| --- | --- |
| Discovery | `adapters/scene.py::team_view` exposed only target XY write paths for a registered SceneSpec. The designer received precisely that catalogue. The original final sidecar identified protected clutter and supplied no bounds for relocating it. |
| Relationships | `spatial.py::separation_factors` compiles authorised axes. It can split a displacement across eligible endpoints. The V3 final capture had one eligible actor, so all six pair recipes moved that actor. |
| Projection and export | `SceneAdapter.project` and `team_usda_writer` could edit target proxies and append new static blocks. The reconstructed clutter was copied at its original pose. Advertising clutter movement alone would have produced a broken binding. |
| Attachments | The source stores a group with a base, a tilted screen and an internal attachment relationship. The ingest retained these as distinct static protected colliders. Moving an individual leaf would separate the assembly. |
| Controller | The pinned `sim/clear_desk.py::discover` reads the registered world bounds of each protected USD prim into its task representation. Its route and contact logic uses those bounds. The SceneSpec stores static blocks as world-space min/max boxes. Neither interface prohibits translating a complete static unit before evaluation. |

## Supported interventions and evidence

- A grant maps an exact direct child of the capture root to X and/or Y baseline-relative offsets in registered metres. The adapter checks that the complete authoring subtree survived ingest, that each member is static protected Cube/Cylinder collision geometry and that relationships stay within the unit. The supported runtime geometry uses the default USD purpose. The adapter rejects a grant on a single attached leaf, a mixed-role assembly, a dynamic frame or an unbound member.
- The exporter edits one transform on the closed root and shifts each member's corresponding SceneSpec bounds. Existing member rotations, attachment targets and relative transforms are preserved. Final QA uses whole member footprints, circular/rectangular support and registered 3D occupancy. The full assembly must still contact the authorised support. Conservative axis-aligned boxes can reject arrangements that a more precise model would accept.
- Two eligible endpoints offer a shared displacement about their midpoint and a separate factor for moving each endpoint alone. A native semantic JSON scene can use the same compiler by declaring permissible translations on both entities. The planner uses the underlying entity-axis gains to collapse linearly redundant recipes. Planar rank measures independent physical edits. Several measurable relationships can still co-vary under one edit.
- On an opted-in registered scene, the adapter screens each primitive and relationship before discovery. It tests nine evenly spaced values plus zero when needed, and advertises the widest contiguous run of passing sampled points. The authorised bounds, probe counts, resulting sampled intervals and rejection reasons appear in `designer.input.context.layout_geometry_checks` for live runs. These are sampled witnesses. Narrow legal regions can be missed. Each realised arrangement still undergoes QA.
- In a discrimination round the planner checks which competing measurements a candidate can vary and which it can hold fixed. Where possible it prioritises a change in the same separation with the earlier mover stationary. A model proposal that exceeds the capability or names a measurement which its motion leaves unchanged at the sampled values is rejected individually. Allocation also checks the proposed placement interval before consuming a direction or simulation slot. It can advance to the next ranked proposal. The manifest distinguishes proposal and planner selections.
- Relocation results use the normal scoped hypothesis ledger, attribution rules and confirmatory evidence requirements. A nominal fixed-policy success and each varied trial remain separate observations. Discriminating experiments can still change clearance to other objects. A controlled pair of measurements does not establish causation.

## Final capture acceptance

The local fixture granted the loose object and the complete attached assembly up to 50 mm of planar displacement per axis. These are **test permissions**. No observation established that all such arrangements represent the real operating domain. Production permissions belong to the scene/task owner.

| Metric | First experiment, target moves | Mixed-fixture follow-up, assembly moves |
| --- | ---: | ---: |
| Accepted environments including control | 8 | 8 |
| Targetâ€“assembly horizontal footprint gap | 11.00â€“73.50 mm | 14.71â€“35.92 mm |
| Targetâ€“goal distance | 1.04987â€“1.08420 m | 1.07713 m throughout |
| Targetâ€“robot start distance | 1.73715â€“1.79192 m | 1.74806 m throughout |
| Target clearance from circular edge | 24.46â€“86.65 mm | 74.25 mm throughout |

The initial motion was predeclared for the test. Its seven distinct variations received four hypothetical successes and three unknown-cause failures, plus a successful nominal control. The ledger retained the competing features. The same layouts labelled uniformly successful led to an exploration round. Labelling the second, assembly-motion batch uniformly successful recorded no observed weakness for that intervention and kept the original association confounded.

V3's archived unrestricted discovery saw 2 translations, 6 separations and 8 insertions. With the two opt-in grants the designer sees 6 translations, 18 separations and 6 insertion choices. Both assembly members now form one placement reference. The planar rank is six. No live OpenAI discovery was run against these new capabilities during this acceptance.

Replaying the archived `p2-live-02` enrichment-only answer under its original domain rejected rank 1 at all nine sampled radii. Rank 2 produced a control and two distinct valid variations that passed local exact-USD preflight. The underlying answer came from a live model. Replaying it used no model call or robot run.

Inspect `adaptive/runs/mobility-acceptance/run-02/evidence.json` and the sibling batch manifests in this worktree. They are local evidence outside Git. The tracked regressions reproduce the checks using the supplied original capture and a Git snapshot of the pinned controller. Two replays produced identical environment rows and USD bytes across all 35 exported rows. All eight discrimination USDs passed local preflight against both the pinned controller checkout and fetched downstream commit `c6310b11be8c0b93621e9231315d5bea08159cce`. The newer revision also ingested the original capture and exported a relocated assembly. The evaluation policy binding remains the pinned revision.

## Run a fresh experiment

Run from the experimental worktree. The preserved venv, capture and team snapshot are local inputs. The following sidecar is a copy for a simulated pilot. Adjust the grants with the owner before interpreting operating-domain coverage.

```powershell
$py = (Resolve-Path adaptive/runs/venv/Scripts/python.exe).Path
$team = (Resolve-Path adaptive/runs/p1-integration/pinned).Path
$capture = (Get-ChildItem adaptive/runs/baseline-115f6a9/input -Filter '*.usda').FullName
$pin = '23e5790b3c52091ec9da6defdf7dfbb07686ab05'
$task = 'Place the designated target in the goal without contacting protected clutter.'
$run = 'adaptive/runs/mobility-live-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
New-Item -ItemType Directory -Path $run -ErrorAction Stop | Out-Null
$side = Get-Content -Raw adaptive/examples/final-capture.ingest.json | ConvertFrom-Json
$grants = @{
  '/Workspace/Assembly_4' = @{ x = @(-0.05,0.05); y = @(-0.05,0.05) }
  '/Workspace/Object_2_Wireless_Mouse1' = @{ x = @(-0.05,0.05); y = @(-0.05,0.05) }
}
$side.adaptive | Add-Member -NotePropertyName movable_clutter -NotePropertyValue $grants
$side | ConvertTo-Json -Depth 20 | Set-Content -Encoding utf8 "$run/layout.ingest.json"
$common = @('--team-spec', "$team/pipeline/spec.py", '--sidecar', "$run/layout.ingest.json", '--robot', 'compact_franka', '--task', $task, '--policy-version', $pin, '--enrichment-domain', 'adaptive/examples/final-capture.enrichment.json')
& $py -B -m adaptive $capture "$run/initial" @common --count 8 --seed 18 --require-openai
& $py -B -m adaptive.examples.antioch_pilot "$run/initial/batch.json" --pipeline-root $team
```

The final command performs local preflight. For owner execution the exact-USD runner requires a clean Git checkout at the controller revision. The frontend should pass the batch manifest and environment ID to that runner. Rebuilding the generated SceneSpec with the web worker's `build_stage(load_spec(path))` loses reconstructed geometry. Render the supplied USD and keep the row's environment ID, asset name and version together.

For moved scenes, `environments[].relocated_clutter` lists the protected prim path, runtime name and expected min/max in metres for each moved member. The owner runner reads `trajectory.json.task.clutter` from the invocation's matching run directory and returns `runs[].results.observed_clutter_bounds`. Observed member names and coordinates must match within 0.051 mm, accounting for the SceneSpec's 0.1 mm rounding. This number is a software binding tolerance. The physical reconstruction uncertainty is larger and has not been independently measured. Missing or stale member bounds leave the outcome unscored. Earlier manifests without relocations retain their previous result format.

After the owner returns matched JSON summaries to the new run's `owner-results` directory, use the same scene, task, sidecar, policy and enrichment domain. Only use results from this experiment. The mobility grants change the scene key and the compound-entity representation.

```powershell
$results = @(Get-ChildItem "$run/owner-results" -File -Filter '*.json' | ForEach-Object FullName)
& $py -B -m adaptive $capture "$run/next" @common --previous "$run/initial/batch.json" --feedback @results --count 8 --seed 19 --require-openai
& $py -B -m adaptive.examples.antioch_pilot "$run/next/batch.json" --pipeline-root $team
```

The frontend can display `experiment.subject`, `endpoint_contrasts`, `geometry_checks`, `requested_contrast.realised_feature_ranges`, `recipes[].gains`, `environments[].features`, `experimental_findings` and `hypothesis_ledger` from each batch. `designer.input` contains the actual API payload on live runs.

## Remaining limits

Yaw edits, articulating joints, rearranging floor obstacles and translating arbitrary dynamic assemblies remain unsupported. Existing rotations and hinge poses are preserved. Adding yaw would require an orientation operation, orientation-aware geometry and a faithful collision/SceneSpec binding. Physical permission, task feasibility, actual simulated performance and real-world reliability each require their own evidence. The current evidence demonstrates software integration, locally loaded USD geometry and feedback-driven experimental decisions under fixture outcomes.

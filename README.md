# Stress-testing robot policies in a captured workspace

Our Alloy Robotics hackathon project turns photos of a real workstation into repeatable tests of a robot policy. Our task is clearing empty drink cans off a desk into a bin. Three robots share one pipeline: a Franka Panda arm on a pedestal beside the desk (bin on the desk), and two mobile manipulators that drive to each can, pick it from the nearest desk edge and carry it to a bin on the floor: a compact indoor robot (our own simple 0.56 m round base with a Franka on a column, the default) and a Clearpath Ridgeback + Franka. We picked the Franka over the SO-101 because Isaac Sim 6.0.1 ships a working Franka IK and gripper controller. We want to know how often the robot succeeds, which layouts expose failures, and whether the test set actually exercises difficult cases.

**Status (1.0)** — Photo or video → reconstructed scene → Antioch scene check → robot evaluation runs end to end. It has been checked with an emulated capture-tool export and with hand-authored scenes; the first real video capture is next. Layout variations and policy training are still to do, and there is no measured success rate yet.

## 1.0 quickstart: photo/video → robot evaluation

```bash
uv sync
uv run python scripts/setup_project.py && uv run antioch auth login && uv run antioch setup   # once per checkout
echo 'OPENAI_API_KEY=sk-...' > .env                                                           # once; git-ignored
uv run python capture/server.py                                                               # open http://127.0.0.1:8765
```

1. **Capture**: in the capture page, or the 3D editor (`uv run python capture/overlay_server.py`, http://127.0.0.1:8766) to drag objects into place before saving, pick a photo or a walkaround video of the desk, enter the desk size if known, and **its height above the floor**. Click **Generate scene**. The vision model reconstructs the tabletop and its objects, and reviews renders against your frames.
2. **Save to pipeline**: writes `captures/<name>/scene.usda` and validates it with `pipeline ingest`. The panel shows which objects became targets (cans), clutter and obstacles, or why the scene was rejected.
3. **Run on Antioch**: publishes the scene, runs `scene_check`, then evaluates the chosen robot, and shows the log and the run's video when done. From a terminal:
   `uv run python -m pipeline ingest captures/<name>/scene.usda --robot compact_franka --eval --seeds 3`

Results land in `outputs/<invocation>/` (`summary.json`, per-run `video.mp4`, trajectory, telemetry).

| Piece | Where | Owns |
| --- | --- | --- |
| Capture tool | `capture/` (`server.py` vision + review loop, `objects.js` USD export) | What the scene looks like: geometry, scale, what each object is (`semantic:class`) |
| Interface | [docs/scene-interface.md](docs/scene-interface.md) | The USD contract between them |
| Ingest | `pipeline/ingest.py` | Validation, frame normalisation, physics, which classes are targets (`--targets`, default `can`) |
| Evaluation | `sim/clear_desk.py` (`scene_check`, `clear_desk`, `clear_desk_mobile`) | Is the scene sound? Can the robot clear it? Why not? |

`uv run pytest` covers both sides, including `tests/test_capture_integration.py`. That test runs the capture tool's real exporter (needs `node`) on a stored model response and ingests the result, so changes to the capture tool that break the handoff fail it.

## Web app: the whole flow in one page

`uv run python webapp/server.py`, then open http://127.0.0.1:8770. Video → reconstructed scene → drag objects
→ pick the robot → click targets, goal bin and robot position → validate and design variations → run the
initial and an adverse scenario on Antioch → watch both videos side by side and download the telemetry
(`.rrd`), video and trajectories. See [`webapp/README.md`](webapp/README.md).

## Adaptive scene variations

`adaptive/` takes a captured scene and generates layout variations of it: targets moved, distances to clutter,
the bin or the robot changed. It preflights them and runs them through `scene_check` and the robot evaluation
on Antioch. The results feed back into the next batch to aim at layouts that break the robot. See
[docs/adaptive-pilot.md](docs/adaptive-pilot.md). `captures/final-capture/` is the real reconstructed desk it
was developed on: a round 60 cm table on a pedestal, a laptop, a mouse and a Red Bull can. Its sidecar corrects
the detected 70 mm can to a 53 mm slim can. Ingest honours that override and keeps the captured pedestal
instead of adding legs.

## Run the pipeline

```bash
uv sync
uv run python scripts/setup_project.py   # once per checkout: unique antioch.yaml
uv run antioch auth login                 # once; then `uv run antioch setup`
uv run python -m pipeline all specs/simple_desk.json --seeds 3 --jitter 0.02   # pedestal Franka
uv run python -m pipeline all specs/mobile_desk.json --seeds 2 --jitter 0.02   # compact indoor mobile robot
uv run python -m pipeline all specs/mobile_desk_ridgeback.json --seeds 2 --jitter 0.02   # Ridgeback + Franka
```

| Stage | Code | What it does |
| --- | --- | --- |
| Scene spec | `specs/*.json`, `pipeline/spec.py` | Desk, robot mount, bin and cans in metres; rejects layouts that are off the desk, overlapping or out of reach |
| Scene USD | `pipeline/build_scene.py` | Writes `build/<name>.usda`: a low desk on legs, the robot pedestal beside it, a 12 cm recycling bin with flared walls and a rim, rigid cans with mass, and `task:role` tags |
| Publish | `python -m pipeline push` | `desk-eval/<name>` in the Alloy asset library, versioned by content hash so republishing is a no-op |
| Evaluate | `sim/clear_desk.py`: `clear_desk` / `clear_desk_mobile`, chosen from the spec's `robot.type` | One Antioch run per seed: the Franka picks each can into the bin; per-can checks and failure reasons (`displaced`, `perched`, `fell_off`, `tipped`, `not_lifted`, `missed_bin`, `dropped`). A `displaced` can records when it left the bin and which can's handling knocked it out |
| Report | `python -m pipeline eval` | Prints a per-run table and writes `outputs/<invocation>/summary.json` with the downloaded artifacts: `video.mp4` (encoded locally from the run's frames, at sim speed), final images, trajectory, and `telemetry.rrd` (camera, can heights, hand, gripper and phase log, also in the console's Telemetry pane) |

**A failure the pipeline caught:** dropping every can at the bin's centre (`--drop-pattern center`) lets can 1 land on can 0 and perch above the rim; carrying can 2 in then shoves it over the back wall onto the floor. The run reports `can 1 displaced at t=19.3 s while handling can 2 (carry)`. Spreading drop points across the opening (`spread`, the default) clears all three. Compare both with `--drop-pattern center spread`.

**Scene contract:** the scenario never assumes geometry. It finds prims tagged `task:role` = `support` (desk), `target` (cans), `goal` (bin, with `task:goal_min`/`task:goal_max` bounds) and `robot_base` (mount). A scanned desk only has to carry the same tags to be evaluated the same way.

### Reconstructed scenes (`pipeline ingest`)

Scenes from the image-to-scene pipeline come in as one USD file, as defined in
[docs/scene-interface.md](docs/scene-interface.md):

```bash
uv run python -m pipeline ingest captures/workspace_proto/workspace.usda --eval --seeds 2
```

Ingest validates the file, assigns roles (labels, then the sidecar, then names) and normalises the frame (floor
at z = 0, desk centred and axis-aligned). It adds legs, rigid cans, the robot and the bin, and writes a flattened
scene, a derived spec and a report to `build/`. Then it publishes the scene and runs `scene_check` on Antioch,
which drops probes and checks the scene is sound with no robot present. Only then does it evaluate the robot, so
a broken scan is reported as a scene problem rather than a robot failure.

Fixed objects on the desk (`clutter`, e.g. the prototype's laptop) are carried over, and a proxy check fails a
run that touches them. Obstacles on the floor are routed around by the mobile robots.
`captures/workspace_proto/` holds the reconstruction pipeline's first prototype and a sidecar that fills in what
it lacks (desk height, cans, robot, bin).

`captures/dummy_office/office.usda` is a synthetic stand-in for the image-to-scene pipeline that follows the spec
exactly, written by `scripts/make_dummy_capture.py`. It has a labelled desk group rotated 12° off-origin, a
laptop, mug and notebook, four cans (one 355 ml), a chair and a cabinet, a visual-only rug, and capture metadata.
It ingests with no sidecar and no warnings. With `--robot compact_franka` it passes `scene_check` and clears 4/4
with no clutter contact. The desk-side Franka is correctly rejected, because a 1.4 m desk puts a can out of its
reach.

### Mobile robots (`clear_desk_mobile`)

Two robot types run the same controller:

- `compact_franka` (default, `specs/mobile_desk.json`): a simple stand-in for a compact indoor mobile manipulator, built in `build_compact_franka`. It is a 0.56 m round base (Fetch/TIAGo-sized footprint, fits an 80 cm doorway) with a bumper, status ring, drive wheels, casters, lidar and depth camera, plus NVIDIA's `franka.usd` bolted to a 38 cm column. It is not a commercial model.
- `ridgeback_franka` (`specs/mobile_desk_ridgeback.json`): Isaac's `Isaac/Robots/Clearpath/RidgebackFranka`, a larger 0.94 × 0.79 m base.

The robot plans a route around the desk and bin (a visibility graph around both, grown by the base's footprint radius), parks square-on to the desk edge nearest each can, picks it top-down with damped-least-squares IK on the arm joints, stows it, drives to the bin and drops it. Extra failure reasons: `dropped_in_transit`, `unreachable`, `knocked_off`; extra checks: a route was found, and the base footprint stayed clear of the desk (bounding-box proxy).

Two things the first mobile runs caught: the Ridgeback asset's finger drives (stiffness 1e7, 1200 N) crush a 15 g can in the solver and launch it, so the scenario uses the standalone Franka's finger drive (400, 7.2 N); and an approach point inside the desk's clearance zone left no route to the bin, which now makes the approach picker try another side.

Building the compact robot also turned up two Isaac details: a PhysX articulation can only be fixed or free at its root, so the planar joints hang off a `world` link that is fixed to the world (as in the Ridgeback asset); and `franka.usd`'s `rootJoint` is a generic joint that leaves the arm loose once re-targeted, so it is switched off and a fixed joint bolts `panda_link0` to the column.

**Mocked for now:** the robot reads can poses directly from the simulator (no camera perception yet), and the desk scene is hand-authored rather than reconstructed from photos. Both mobile bases move on virtual planar joints (x, y, yaw), not by wheel–floor contact; the compact base's wheels are visual only. The arm uses a scripted phase machine, not a learned policy.

`sim/franka_probe.py` checks NVIDIA's stock Franka pick-and-place on Antioch; it passed on Isaac 6.0.1 (cube placed 1.7 cm from target). `sim/mobile_probe.py` measures the Ridgeback + Franka (joint names, footprint, arm mount 0.30 m ahead of the base centre at 0.28 m) and checks base driving and arm IK.

### Automatic Alloy follow-up for failed evaluations

The evaluation runner processes each failed run after saving Antioch's summary. It uploads an MCAP and metadata to Alloy Storage, waits for ingestion, and asks the Alloy agent to diagnose the run from its `/result` record. If the trajectory is missing the export contains the available results. Successful runs skip the hand-off.

Set `ALLOY_API_KEY` in the project environment or `.env` for Storage. On the runner, install the Codex CLI with app-server MCP support and authorize Alloy once:

```sh
codex mcp login -c 'mcp_servers.alloy.url="https://aus.usealloy.ai/mcp"' alloy
```

Each run directory holds `alloy-upload.json` (Storage key, file ID, conversation ID, or last error) and, once answered, `alloy-agent.json` (Alloy's answer and provenance). Agent questions use Alloy credits. To resume after a network, ingestion or authorization failure, run `uv run python -m pipeline alloy-failures outputs/<invocation_id>`. This reuses recorded uploads and conversations and skips completed answers.

### Alloy missions (`pipeline alloy`)

Each downloaded Antioch run becomes an Alloy mission: a folder holding `run.mcap`, `metadata.json` and `diagnosis.json`. `--upload` sends the first two to Alloy Storage using `alloy-sdk`, which reads `ALLOY_API_KEY` from `.env`:

```bash
uv run python -m pipeline alloy outputs/<invocation_id> --upload  # -> uploads/sdk-uploads/desk-eval/<scene>-<run>-<hash>/
```

**The MCAP.** Its messages are JSON, using the official Foxglove schemas and a ROS `DiagnosticArray`:

- `/tf`: base and hand poses
- `/scene`: desk, clutter, bin volume and the moving cans
- `/task/state`: controller phase, positions, and hand–can and base–can distances
- `/events`: phase changes, clutter contacts, per-can outcomes and failed checks
- `/diagnostics`: shown under Alloy's Inspect → Diagnostics
- `/diagnosis` and `/result`
- `/camera/review`: review camera frames at 10 Hz

Message times are the run's approximate wall-clock start plus simulation seconds.

**metadata.json.** Flat filter keys: scene, robot, outcome, failure reasons, failed checks, `likely_cause` and `diagnosis_summary`.

**The diagnosis.** For each can that did not reach the bin, it records:

- the measured evidence, compared with the cans the same run cleared
- hints labelled `controller` or `environment`
- the counterfactual runs that would settle which one it is

**Tested with Alloy on 5 December 2026.**

- The SDK upload ingested in under a minute, and Inspect listed all topics with their schemas.
- The sidecar's keys were attached to the recording.
- The SDK upload lands in Storage only; it does not create a mission. Missions → Upload, with the same two files, does.
- Alloy's agent, asked about the IMG_2125 run in Storage, reached the same diagnosis from `/events`, `/diagnosis` and `/task/state`, citing timestamps:
  - can 2's descent was blocked at 51.0 s by the bottle contact (proxy)
  - it missed the grasp pose by 3.2 cm, against at most 0.7 cm on the cleared cans
  - it reached the can horizontally, to within 0.1 cm
- The agent added one finding of its own: the controller went on to close and lift although the descent had failed, so there is no recovery step.

## AI tools used

- Claude Code (Claude Opus 5.5): pipeline, scenario and test code, and planning.
- OpenAI Codex: earlier README drafting.

## Pipeline

```mermaid
flowchart TD
    A[Phone photos or frames from a video] --> B[Scaled desk scene with collision geometry]
    B --> C[Generate reproducible layout variations]
    C --> D[Training layouts and demonstrations]
    C --> E[Held-out evaluation layouts]
    D --> F[Train or fine-tune a policy]
    F --> G[Freeze policy version]
    H[Existing baseline policy] --> G
    G --> I[Run Antioch simulation trials]
    E --> I
    I --> J[Score outcomes and replay failures]
    J --> K[Report success, uncertainty and test coverage]
```

## Build checklist for four people

| Owner | Can start immediately with | Handoff |
| --- | --- | --- |
| 1 · Capture and reconstruction | A phone, desk, laptop, cube, tray and ruler | A scale-checked scene with separately movable objects |
| 2 · Layout generation | Measured desk dimensions and a temporary scene | Versioned manifests for training, routine tests and stress tests |
| 3 · Simulation and policy | The Antioch starter arm and one hand-authored layout | One machine-readable result per trial plus replay evidence |
| 4 · Evaluation and demo | The success definition and sample trial records | A coverage report, success estimates and a replayable failure |

### 1. Capture and reconstruct the desk

- [ ] Collect overlapping photos or extract sharp frames from a phone video. Record a reference length, the robot base location and an independent measurement of the laptop screen edge.
- [ ] Use Polycam or another capture tool to build the scene. Align it with the robot base in metres. Separate the desk, laptop base, screen, cube and tray so moving the laptop also moves its visible geometry and collision surfaces.
- [ ] **Acceptance check** — Compare the simulated screen edge with the measured one and record the error. Drop a cube onto the desk and verify that it settles on the tabletop.

### 2. Generate variations and reserve the test sets

- [ ] Vary laptop position and lid angle, cube start position and tray location within explicit bounds. Give each layout an ID, random seed, scene version, object poses and intended difficulty category.
- [ ] Generate ordinary layouts, tight-clearance layouts, blocked approaches and deliberately unreachable goals. Reject accidental geometry overlaps. Establish feasibility independently of the policy: use a known successful path for reachable controls and a target beyond the arm's maximum reach for an unambiguous unreachable control. Mark uncertain cases for review.
- [ ] Reserve held-out layouts before tuning. Keep near-duplicates together in a single split and save the generation rules. Keep the ordinary test sample and deliberately difficult stress suite separately identifiable.
- [ ] **Acceptance check** — Replaying an ID reconstructs the same layout. The manifest includes a reachable control, a borderline case and an unreachable control.

### 3. Run policies in Antioch

- [ ] Load the base scene and SO-101 in the [Antioch hackathon starter](https://github.com/antioch-robotics/alloy-hackathon). Publish the reusable assets once. Have scenario code read a manifest entry, apply its transforms, set the cube and tray, and load the selected policy.
- [ ] Run one reachable baseline trial end to end. Then dispatch the held-out layouts and record the scene ID, policy version, seed, Antioch run ID, final cube position, laptop contact, timeout or stop reason, and replay or trajectory. Track simulator errors separately and retain the original trial ID on retry.
- [ ] For the training experiment, collect successful demonstrations or other learning signals on the training layouts. Layout files alone supply no target actions. Compare a policy trained on the original desk with one trained across variations, using the same starting model and training budget. Freeze both before evaluation.
- [ ] **Acceptance check** — The same held-out layout can be run against either policy and its result traced back to the exact inputs.

### 4. Test the success-rate claim and expose rare failures

- [ ] Define success before running trials. On reachable layouts, require the cube to reach the tray within the time limit with zero laptop contact. On known unreachable layouts, score whether the robot reports inability or stops without contact within the limit. Record a timeout separately from a deliberate stop.
- [ ] Audit difficulty. Show counts by feasibility and difficulty, the range of screen angles and clearances tested, and outcomes for each group. Replay the closest successful pass and a failure. Keep a held-out test frozen if failures are used to develop the next policy.
- [ ] Report successes over eligible trials and a 95% interval for the ordinary test sample. Use independent sampled layouts as the unit of evidence. Repeats on the same desk layout share the same geometry. Report stress-suite outcomes separately because we deliberately oversample difficult cases.
- [ ] If assessing a target rate, record the target and intended layout distribution up front. Claim the target is supported in simulation only when the lower confidence bound clears it. Otherwise report the measured rate and uncertainty. Real-world reliability requires physical trials.
- [ ] **Acceptance check** — A reader can see what was tested, how many cases were hard, where the robot failed, and how much evidence supports the headline number.

## First end-to-end demo

Capture one desk, generate three layouts, and run the same policy on all three: an unobstructed transfer, a laptop near the arm path, and a tray beyond reach. Show the original capture beside each simulated layout, the expected behavior, the observed outcome and the replay. This proves the pipeline works. Estimating a reliable success rate takes a larger held-out sample.

## AI-TOOLS USED

Antioch, Astra 6.2, Alloy

## Try the desk capture prototype

Open `capture/index.html` in a desktop browser. Select a photo or select a frame from a video, enter the desk dimensions, screen length and lid angle, and click the seven indicated points. Download `workspace.usda` to obtain a metre-scaled, Z-up USD asset with static collision geometry for the desktop, laptop base and screen. The asset origin is at tabletop height at the first marked corner. Align this origin with your scenario before running the arm.

The prototype fits rectangular geometry using a planar perspective transform. Use the laptop footprint at desk level when marking its corners. The base thickness (18 mm), screen thickness (7 mm) and tabletop thickness (30 mm) are approximations. Capture is local and manual; automatic detection, multi-view reconstruction and Antioch runtime validation are pending.

### Interactive 3D tabletop editor

From the repository root, set `OPENAI_API_KEY` in your local `.env` file and start the editor:

```sh
uv run python capture/overlay_server.py
```

Open [the local 3D editor](http://127.0.0.1:8766/), select a walkaround video, and click **Generate 3D scene**. You can enter measured desk dimensions before generating. The editor sends up to six sampled frames together in one vision request. Drag objects on the desk, drag the background to orbit, or use **Top view** for placement. Scene edits and validation run locally.

**Download USD scene** saves the edited poses and attachments. An overhang shows a warning and allows export. Intersecting solids or separated attachment surfaces block export until you adjust the placement. Enter the **desk height above the floor**, then use **Save to pipeline** and **Run on Antioch**, as on the capture page. Both pages export through `capture/usd_export.js`, so edited scenes carry the same class labels, desk height and capture metadata. The pipeline step is shared too (`capture/pipeline_panel.js`).

### AI-assisted tabletop capture

The capture covers the tabletop surface and the objects it carries. Photograph the outline from above and include an angled view for object heights and laptop lid tilt.

Set `OPENAI_API_KEY=your-key` in a local `.env` file at the repository root (ignored by Git), then run `uv run python capture/server.py` from the repository and open http://127.0.0.1:8765. The optional `OPENAI_MODEL` variable selects a vision model supporting Responses structured outputs (default `gpt-4.1`). Pick a photo or a walkaround video. For video, the browser samples 20 frames across the clip. On Generate, it sends a numbered contact sheet to select the most overhead usable frame, then includes that full-resolution sampled view first alongside up to five distinct walkaround views. If no overhead view exists it labels the best available layout view. Click **Generate scene** to analyze those views together. Review the returned part names and download one USD scene. For a single-frame comparison, pause the video and select **Use only this frame**. You may supply desk width, depth, or both in centimetres. The selected images and any reference dimensions are submitted; the exported desktop uses the supplied dimensions exactly. API usage is billed to the configured account.

The model estimates desk dimensions, object poses and angles from the selected views. Keep the desk still and move the camera. Multi-view inference estimates geometry without calibrated triangulation. Each predicted part becomes a static box or cylinder collider. Single-view estimates can miss objects, guess occluded surfaces, or misjudge clearance; compare task-critical dimensions with physical measurements before using the scene for evaluation.

The generator renders three views of each candidate and asks the vision model to compare them with the original frames. It applies up to 25 corrections and reviews the final candidate. The UI shows the exported geometry, review findings, and whether differences remain. Scene generation uses 2 to 27 API requests, plus one view-selection request for a new video.

Connected parts share a USD assembly transform. Move that assembly to relocate the whole object. Each child records its parent and connection type. Laptop lids rotate about their geometric hinge. These are editable static collision assemblies; dynamic joint simulation requires a separate physics setup.

# Stress-testing robot policies in a captured workspace

Our Alloy Robotics hackathon project turns photos of a real workstation into repeatable tests of a robot policy. Our first task is for an SO-101 arm to move a cube into a tray on a desk with an open laptop. We want to know how often the robot succeeds, which layouts expose failures, and whether the test set actually exercises difficult cases.

**Status** — Implementation plan. The checkboxes below describe work to be completed. We have no measured success rate yet.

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

## Try the desk capture prototype

Open `capture/index.html` in a desktop browser. Select a photo or select a frame from a video, enter the desk dimensions, screen length and lid angle, and click the seven indicated points. Download `workspace.usda` to obtain a metre-scaled, Z-up USD asset with static collision geometry for the desktop, laptop base and screen. The asset origin is at tabletop height at the first marked corner. Align this origin with your scenario before running the arm.

The prototype fits rectangular geometry using a planar perspective transform. Use the laptop footprint at desk level when marking its corners. The base thickness (18 mm), screen thickness (7 mm) and tabletop thickness (30 mm) are approximations. Capture is local and manual; automatic detection, multi-view reconstruction and Antioch runtime validation are pending.

### Interactive 3D tabletop editor

From the repository root, set `OPENAI_API_KEY` in your local `.env` file and start the editor:

```sh
uv run --python 3.12 capture/overlay_server.py
```

Open [the local 3D editor](http://127.0.0.1:8766/), select a walkaround video, and click **Generate 3D scene**. You can enter measured desk dimensions before generating. The editor sends up to six sampled frames together in one vision request. For marker-based placement, lay the printed 6 × 4 ArUco board (DICT_4X4_50, IDs 0–23 in row order) flat on the tabletop and keep it stationary throughout the walkaround. Capture a high view with the desk outline, object bases and at least six readable markers spread across rows and columns. The default spacing between neighboring marker centers is 65 mm. If your print was resized, enter its measured spacing under **ArUco board settings**.

OpenCV scans the sampled video frames locally and prioritizes views with readable markers. The single vision request identifies the objects and their image landmarks. The editor rectifies marked views to a common overhead map. For a round desk it looks for the same circular rim in multiple views. For laptops, bottles and mice it also intersects locally detected silhouettes across views to locate the footprint. A higher slice of the laptop identifies the display side of the hinge. The first silhouette run downloads YOLO11s-seg weights (about 21 MB) to the local cache. The editor reports which placements used the board. Heights, obscured objects and shapes are still estimated. Videos without a usable board retain the vision-only workflow.

Drag objects on the desk, drag the background to orbit, or use **Top view** for placement. Scene edits and validation run locally.

**Download USD scene** saves the edited poses and attachments. An overhang shows a warning and allows export. Intersecting solids or separated attachment surfaces block export until you adjust the placement.

### AI-assisted tabletop capture

The capture covers the tabletop surface and the objects it carries. Photograph the outline from above and include an angled view for object heights and laptop lid tilt.

Set `OPENAI_API_KEY=your-key` in a local `.env` file at the repository root (ignored by Git), then run `uv run --with pillow --with numpy python capture/server.py` from the repository and open http://127.0.0.1:8765. The optional `OPENAI_MODEL` variable selects a vision model supporting Responses structured outputs (default `gpt-4.1`). Pick a photo or a walkaround video. For video, the browser samples 20 frames across the clip. On Generate, it sends a numbered contact sheet to select the most overhead usable frame, then includes that full-resolution sampled view first alongside up to five distinct walkaround views. If no overhead view exists it labels the best available layout view. Click **Generate scene** to analyze those views together. Review the returned part names and download one USD scene. For a single-frame comparison, pause the video and select **Use only this frame**. You may supply desk width, depth, or both in centimetres. The selected images and any reference dimensions are submitted; the exported desktop uses the supplied dimensions exactly. API usage is billed to the configured account.

The model estimates desk dimensions, object poses and angles from the selected views. Keep the desk still and move the camera. Multi-view inference estimates geometry without calibrated triangulation. Each predicted part becomes a static box or cylinder collider. Single-view estimates can miss objects, guess occluded surfaces, or misjudge clearance; compare task-critical dimensions with physical measurements before using the scene for evaluation.

The generator renders three views of each candidate and asks the vision model to compare them with the original frames. It applies up to 25 corrections and reviews the final candidate. The UI shows the exported geometry, review findings, and whether differences remain. Scene generation uses 2 to 27 API requests, plus one view-selection request for a new video.

Connected parts share a USD assembly transform. Move that assembly to relocate the whole object. Each child records its parent and connection type. Laptop lids rotate about their geometric hinge. These are editable static collision assemblies; dynamic joint simulation requires a separate physics setup.

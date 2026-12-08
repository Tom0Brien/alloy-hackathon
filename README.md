# realsim

Phone video of a real room → photo-textured, physically valid **MuJoCo** digital twin (URDF + MJCF) →
a robot performs tasks in it, recording its **onboard cameras** → the original video is used to make
those camera feeds **photoreal**.

![pipeline stages on the synthetic test capture](docs/showcase.jpg)

*Synthetic test capture, CPU only. 1: a keyframe from the input video. 2: the reconstructed MuJoCo
scene rendered from the same camera. 3: the Google Robot's head and wrist cameras during a
pick-and-place. 4: the same frames with real video pixels reprojected in, before any image model.*

![your desk: IMG_2125](docs/desk_img2125.jpg)

*The hackathon desk (IMG_2125, 14 s iPhone walkaround), CPU path. From left: a frame from the video;
the reconstructed MuJoCo scene from the same camera; the Google Robot picking up the Red Bull can, seen
from one of the video's own camera poses with real video pixels reprojected in; its wrist camera
holding the can.*

![real video: Mip-NeRF 360 kitchen](docs/kitchen_real.jpg)

*Real video (Mip-NeRF 360 "kitchen", CPU path: COLMAP + MiDaS DPT). From left: a real frame; the
reconstructed MuJoCo scene from the same camera; the Google Robot's head and wrist cameras while it
grasps the red pouch on the table.*

```mermaid
flowchart LR
  V[phone video] --> F[keyframes]
  F --> R[MapAnything / VGGT<br/>poses + metric depth]
  R --> A[gravity + metric alignment<br/>floor z=0]
  A --> T[TSDF fusion<br/>room 2 cm, work surface 5 mm]
  T --> S[segment: support, legs,<br/>objects, obstacles]
  S --> B[objects: 2.5D solids, primitives /<br/>hull / CoACD, mass, friction]
  T --> X[projective texture baking<br/>from the video]
  B & X --> SP[scene.json]
  SP --> U[URDF + MJCF]
  U --> VAL[validate: physics, URDF,<br/>coverage, render vs video]
  VAL --> AG[Claude agent loop<br/>render / compare / edit / validate]
  AG --> SP
  U --> RB[Panda + wrist & head cams<br/>mink IK, tasks, outcome checks]
  RB --> REC[RGB + depth + seg + poses]
  REC --> E[retrieve reference frames by view overlap<br/>reproject real pixels with sim depth]
  R --> E
  E --> M[Gemini / GPT Image keyframes + flow,<br/>or Cosmos Transfer video]
  M --> OUT[photoreal onboard video]
```

## Stages

| Stage | Command | What it does | Main code |
|---|---|---|---|
| 1. Keyframes | `realsim frames` | Sharpest frame per time window; drops near-duplicates | `ingest/frames.py` |
| 1. Reconstruction | `realsim reconstruct` | **MapAnything** (metric, default, GPU), **VGGT** (GPU), or **colmap** (CPU: COLMAP poses + MiDaS DPT depth, aligned to COLMAP's sparse points with a smooth per-frame correction, then filtered by multi-view consistency) gives per-frame pose + depth + confidence. RANSAC finds horizontal planes; gravity comes from the work surface, the floor goes to z = 0 and the table is centred on the origin. Confidence-weighted TSDF at two resolutions | `recon/` |
| 2. Scene build | `realsim build` | Table top fitted as a local plane; objects = clusters seeded 1.2 cm above it. Legs and obstacles come from a 2D occupancy of vertical structure, split into boxes. Each object becomes a closed 2.5D solid; collision is a **primitive** when the footprint IoU says so, otherwise a **convex hull**, otherwise **CoACD**. **Projective texture baking** copies video pixels into a UV atlas (exposure-compensated, seam-smoothed). Writes `scene.json`, per-object + scene **URDF**, **MJCF** | `scene/` |
| 2. Checks | `realsim validate` | Compiles MJCF and URDF; interpenetration; 2 s settle test (floating, sunk, sliding, tipping, falling); density; collision covers observed points; renders every keyframe pose → PSNR / SSIM / depth error / per-object silhouette IoU | `scene/validate.py` |
| 2. Autofix | `realsim autofix` | Settle-and-snap, mass sanity, speckle removal | `scene/autofix.py` |
| 2. Agent | `realsim agent` | **Claude (Agent SDK)** with tools: `scene_summary`, `render_compare` (video vs sim, objects labelled, optional collision overlay), `view_object`, `update_object` / `add_object` / `remove_object` / `update_scene`, `validate`, `finish`. It can also edit `scene.json` directly. Loops until validation passes | `agent/` |
| 3. Robot | `realsim tasks` | Menagerie **Google Robot** (default: the Everyday Robots / RT-1 mobile manipulator, parked beside the table, head camera + added wrist camera) or **Franka Panda** (`--robot panda`, on a pedestal). The robot parks where it can reach the most graspable objects. **mink** differential IK. Pick-and-place with outcome checks (`not_lifted`, `dropped_in_transit`, `missed_target`, `tipped`, `knocked_other_objects`, `fell_off`). Records RGB, depth, segmentation, camera poses and a no-robot shading pass | `robot/` |
| 4. Enhance | `realsim enhance` | For each robot frame: pick the video keyframes that see the same surfaces (visibility-tested view overlap), reproject their real pixels using sim depth, re-apply the robot's shadow, then run **Gemini 3 Pro Image** / **GPT Image** on keyframes and propagate by optical flow, or **Cosmos Transfer** on the whole clip | `enhance/` |
| Optional | `realsim splat`, `tasks --splat` | **Gaussian splat** (gsplat) of the capture in the same frame. Object Gaussians move with their simulated pose, and the robot is composited by depth | `splat/`, `render/hybrid.py` |

`realsim all video.mp4 --run runs/<name>` runs everything. Each stage reads and writes `runs/<name>/`,
so any stage can be re-run on its own.

## Quick start: CPU, synthetic capture (about 4 minutes)

```bash
uv venv -p 3.12 && source .venv/bin/activate
uv pip install -e ".[collision,dev]"
realsim synth runs/_synth                       # renders capture.mp4 of a known tabletop scene
realsim all runs/_synth/capture.mp4 --run runs/demo --backend oracle --capture-dir runs/_synth \
    --no-agent --enhance-backend classical --res 320x240 --fps 10
pytest -q                                       # 16 tests, ~2 min
```

The **oracle** backend stands in for MapAnything on CPU. It returns true poses with rendered depth,
degraded with feed-forward-style errors: a per-frame scale error, smooth depth warp, pixel noise and
pose jitter, all in an arbitrary output frame. Everything downstream then runs on realistic inputs
whose answer is known. MuJoCo Menagerie is cloned into `third_party/` on first use (or set
`REALSIM_MENAGERIE`).

## Robots

`--robot google_robot` (default) or `--robot panda`. A robot is a `RobotDef` in `robot/compose.py`:
the Menagerie model, arm joints, gripper drives, TCP, reach, mount ("floor" for mobile bases parked
beside the table, "pedestal" for fixed arms), camera mounts and a gain tune-up. Adding Stretch or
TIAGo is a new entry.

Google Robot specifics:
- Menagerie gives it a fixed base and a 7-joint arm, starting with torso yaw.
- Its two hinged fingers open about 15 cm.
- Its servo gains are scaled 8× so the arm tracks position commands under contact.
- The real robot's head camera is modelled as a fixed camera at the head, aimed at the work surface.
- The wrist camera is an addition.

On the synthetic scene it completes pick-and-place with 1.4–3.3 cm placement error.

## Real test videos

```bash
uv pip install -e ".[colmap,collision]"
python scripts/fetch_test_videos.py              # runs/videos/kitchen.mp4, room.mp4 (not committed)
realsim all runs/videos/kitchen.mp4 --run runs/kitchen --backend colmap --scale 0.163 --table-height 0.75 \
    --no-agent --enhance-backend classical --res 384x288 --fps 10
```

`kitchen.mp4` is 25 frames of a real 360° walkaround of a dining table with a LEGO bulldozer: the
Mip-NeRF 360 "kitchen" scene as packaged in VGGT's examples. MapAnything and VGGT need GPU weights
from Hugging Face. This sandbox could not reach Hugging Face, so the real-video path was built and
tested on CPU.

What happened on the kitchen video (CPU, about 5 minutes end to end):
- COLMAP registered 23/25 frames at 0.36 px reprojection error.
- DPT depth agrees with COLMAP's points to 1.1% (median) after local alignment. 56% of pixels pass the multi-view check.
- The floor is never in view, so scale came from the orange placemat, assumed to be a standard 45 × 30 cm. The table height was assumed to be 0.75 m.
- The scene validates with no physics issues after autofix, which extended the tabletop under objects resting beyond the filmed part of the table and boxed two unstable mesh colliders. Render vs video: depth error 1.6%. PSNR is lower than synthetic (14.7 dB), because the far background was barely filmed.
- The bulldozer reconstructs but comes out as two clusters. Some table clutter shows up as small objects. Merging, labelling and dropping these is the agent's job. Not run here: no API key.
- The Google Robot grasps and lifts the red pouch at the table's corner, then drops it in transit. Its convex-hull collider is a poor model of a soft pouch.

Real video is much harder than the synthetic scene. Expect to use the agent and a GPU backend for
production scenes.

### The hackathon desk (IMG_2125)

```bash
realsim all IMG_2125.MOV --run runs/desk --backend colmap --table-height 0.74 --no-agent \
    --enhance-backend classical --res 512x384 --fps 15
```

The video is not committed: it shows people. The 0.74 m desk height comes from the hackathon capture
(`captures/img-2125`, `floor_z = -0.74`). Results, CPU, about 12 minutes end to end:
- **Reconstruction:** COLMAP registered 48/48 keyframes (0.54 px).
- **Scale:** came from the desk height with the floor in view. The desk measures 1.43 × 0.88 m against the team's 1.60 × 0.80 m.
- **Validation:** no physics issues. Depth error 2.6%, PSNR 14.6 dB, SSIM 0.41.
- **Robot:** the Google Robot picks up the Red Bull can and places it within 1.0 cm.
- **Failed tasks:** the Coke can (only half of it was reconstructed, so it slips) and a small 3–6 cm item it fails to lift.

What made real footage work (all general fixes, not tuned to this video):
- **Gravity:** taken from the cameras' horizontal image axes (phones are held without roll).
- **Plane search:** clears a wide band per plane, so noisy desk "slabs" don't hide the floor.
- **Obstacles:** an exact grid cover, so boxes never swallow the desk next to them.
- **Glare rejection:** view selection uses photo-consistency (median colour), which removes window reflections in the glossy desk.
- **Flat surfaces:** desk and floor vertices are snapped onto their planes, with a full textured patch under the desk.
- **Lighting:** baked textures stay near 1× brightness, and robot materials get some self-illumination.
- **Observer camera:** placed at one of the video's own poses. The twin matches reality best from viewpoints that were filmed, so this is the most realistic way to watch the robot.

The robot's own head and wrist views look down on surfaces the walkaround only saw at shallow
angles, so their textures stretch. That is where an image model (`--enhance-backend gemini`) or a
GPU reconstruction pays off most.

### High-fidelity path: photogrammetry + instance lifting + photographic backdrop

```bash
uv pip install -e ".[colmap,collision,instances]"
micromamba create -p third_party/mvs -c conda-forge openmvs   # or set REALSIM_OPENMVS=<bin dir>
realsim all IMG_2125.MOV --run runs/desk_hq --backend photogrammetry --no-agent --res 480x360 --fps 15
python -c "from realsim.project import Run; from realsim.render.replay import replay; \
  replay(Run.at('runs/desk_hq'), 'pick_can', video='IMG_2125.MOV')"
```

![real video vs twin, same camera path](docs/desk_hq_replay.jpg)

*Left: the iPhone video. Right: the MuJoCo twin rendered from the same camera pose (the Google Robot's
head is visible at the back left).*

![Google Robot picking the Red Bull can](docs/desk_hq_robot.jpg)

*The Google Robot picks the Red Bull can and places it 1.4 cm from the target, upright, with nothing
else disturbed. Placement now also avoids standing where the arm would sweep other movable objects. The observer viewpoint is chosen by ray-casting a ring of candidate views for clear lines of
sight to the robot and its target, preferring directions the video was filmed from.*

The earlier CPU path guessed depth one frame at a time (MiDaS) and fused it in a TSDF. Single-image
depth is never consistent enough between frames for sharp geometry, so the desk came out blobby and
the textures were smeared. Three changes fix this:

1. **Multi-view stereo instead of single-image depth (`recon/photogrammetry.py`).** COLMAP SfM runs on
   120 keyframes at 1920 px. OpenMVS then densifies, meshes and textures the result (seam levelling
   is off: the conda build's leveller blackens faces). The output is one textured mesh of about 390k
   faces with a 4K atlas, and it is used directly as the MuJoCo visual. Per-frame depth is rendered
   from that mesh, so every later stage (alignment, segmentation, enhancement, validation) gets
   consistent geometry. On IMG_2125, COLMAP registered 120/120 frames at 0.66 px, and OpenMVS
   produced 1.79M dense points. Screens, keyboards, stickers and can labels are readable.
2. **Semantic instances lifted to 3D (`recon/instances.py`, `scene/segment.py`).** YOLOv8x-seg masks
   on every second keyframe are lifted onto mesh vertices with a depth z-test. Detections of the
   same object are associated across frames by class and 3D centroid, and the result is trimmed to
   the vertices most views agree on. Each object takes its class prior (role, graspability, mass).
   Round classes get an upright-cylinder fit, with the height taken where the mesh column above the
   axis ends. Geometric clusters with no detection become static clutter.
3. **A photographic room instead of a grey void (`scene/backdrop.py`).** MVS cannot match white walls,
   carpet or glass, and people walk through the shot. A room box is fitted where the dense points
   stop (floor at z = 0, four walls, a ceiling). Each of its texels takes the per-channel median of
   every frame that sees it unoccluded, using the mesh's rendered depth as the z-test. The median
   removes most transient people and glare. The MVS mesh is kept only on and around the desk.

4. **Metric scale from the objects in the scene (`recon/metric.py`).** The first version scaled the
   world so that the floor-to-desk distance was 0.74 m. The "floor" it found was the chair seats, so
   the whole twin came out about 2.6x too large. Laptops were a metre wide, the phone was held 3 m off
   the ground, and the real-size robot closed its gripper on a 6 cm collider inside a can that was
   drawn 2.6 times too big. Now every YOLO mask in every frame votes: it is back-projected in that one
   view, and its footprint is compared with the class's real size (phone, mouse, bottle, can,
   laptop). That gives 445 votes on IMG_2125, a per-class weighted median, and a correction of x0.382.
   Two independent checks agree. The phone now sits 0.88 m above the desk, and the desk comes out
   1.57 x 0.78 m, which is a standard 1600 x 800 office desk. With the scale known, a "floor" only
   0.34 m below the desk is rejected, and the floor is placed one desk-height down.
5. **Colliders where the pixels are.** A can's cylinder collider is centred on its own visual faces.
   The fingers close round a slim can at mid-height, not on a 2 cm rim. For round objects, the
   closing direction is the yaw with the most room, so the gripper does not push into a neighbouring
   laptop. Autofix repeats its freeze pass, because freezing one object can unsettle the object next
   to it.

6. **Object parse from silhouettes (`scene/parse.py`).** Stereo loses the shiny or clear upper half of
   cans and bottles. Each movable instance is rebuilt as a visual hull: in every view, the YOLO mask
   containing the object's axis carves a 2 mm voxel grid. A pixel outside the mask only carves when
   nothing nearer the camera is there (the scene depth is the z-test), so an occluder does not bite a
   hole. The hull is meshed with marching cubes, baked with the video's pixels, and sets the
   collider's size and centre. A pre-pass removes double detections (the silver bottle was also
   detected as a "mouse"). Neighbours split the space between them, and a concave static object
   beside a movable one (an open laptop next to two cans) gets a convex decomposition. With that, no
   movable object has to be frozen any more.

7. **Scene clean-up and a standard simulation environment (`scene/cleanup.py`, default
   `environment="studio"`).** The raw reconstruction is honest but messy, so the scene is rebuilt the
   way simulation scenes are usually made:
   - **Environment.** The filmed room (and the people in it) is replaced by MuJoCo Menagerie's
     standard gradient sky and checker ground. The photographic room is still available with
     `environment="photo"`.
   - **Desk.** It becomes a flat slab on plain legs. Its texture is the desk's own wood, taken from
     the cleanest patch of the capture and resynthesised seamlessly along the grain. The sheets of
     paper lying on it are kept from the capture. Glare, smears, shadows and the undersides of things
     go, and the desk under a movable object is plain wood. Flat "books" (paper) become part of the
     desk texture instead of being objects.
   - **Mesh pieces.** Every piece loses stretched triangles (edges over 3 cm) and crumbs (pieces under
     3 cm² or 1.5 cm across). Desk-coloured faces at desk level are the old desk mesh, so they go;
     a laptop's dark keyboard at the same height stays.
   - **Room obstacles** (chairs) are dropped with the room.
   - **Enhancement** is limited to the desk volume. Only the desk gets the video's pixels, and the sky
     and floor are not painted with the filmed room.

8. **Full-resolution stereo and per-object refinement (`recon/photogrammetry.py`,
   `scene/refine.py`).** At half resolution the stereo depth on a desk filmed from about 1 m wobbles
   by roughly 1 cm, which is as tall as a laptop's keyboard, so small objects fell apart. Densifying
   at full resolution (capped at 1440 px, 4 neighbour views) gives 3.0M dense points instead of
   1.8M. It took 79 min on 2 CPU cores for 120 frames, and minutes with a CUDA build of OpenMVS. With
   it, laptops come out whole (keyboard, trackpoint and lid together), and cables, the mouse and the
   cans are legible. Static objects with enough support are then rebuilt one by one. Dense points
   are labelled by multi-view mask voting: a point must lie inside the object's (eroded) mask in
   most views that see it. Each object's points then go through screened Poisson, and the surface is
   baked from the full-resolution frames. When there is no floor in view, a handheld-camera prior
   gives the provisional scale that the object-size check corrects. Place targets that are blocked
   or out of reach move to the nearest free, reachable spot on the desk.

9. **Whole objects from mask tracks, and the real room around a clean desk
   (`recon/instances.py: track_lift`, `environment="room"`, the default).** Associating masks by 3D
   centroid had split laptops into lid and keyboard and made duplicates. Now each eroded mask in each
   frame claims the dense points it sees. Masks of one class that share most of their points (overlap
   divided by the larger mask, so one mask covering two laptops cannot bridge them) form a track, and
   points join the track that contains them in most views that see them. On this desk that gives
   exactly the four laptops, whole, plus bottles, mouse and phone. Shiny cans with few stereo points
   keep their mesh instances and silhouette hulls. Objects with enough points (400 static, 3000
   movable) are rebuilt by screened Poisson and baked at full resolution. The room is a room box
   textured with the per-texel median of the full-resolution frames, with people (YOLO "person",
   dilated) excluded, so the chairs, blinds, pillar and carpet are there and the hackathon crowd is
   not. The desk, objects and enhancement stay as in the studio scene; `environment="studio"` gives
   the synthetic checker world. The observer camera stays within the region the video was filmed
   from, where the backdrop is right.

![the twin in its room](docs/desk_hq_room.jpg)

Measured against the video at its own camera poses (`realsim validate`):

| | PSNR | SSIM |
|---|---|---|
| COLMAP + MiDaS + TSDF (before) | 14.6 dB | 0.41 |
| + OpenMVS photogrammetry | 15.0 dB | 0.59 |
| + photographic backdrop | 17.1 dB | 0.63 |
| + true metric scale (room box refitted, desk patch lowered) | 16.6 dB | 0.59 |
| + object parse (visual hulls) | 16.3 dB | 0.58 |
| studio environment, half-res stereo (room deliberately not reproduced) | 9.1 dB | 0.35 |
| studio environment, full-res stereo + refinement | 10.9 dB | 0.45 |
| room environment (people masked), mask tracks | 16.1 dB | 0.57 |

With the studio environment, the whole-frame PSNR/SSIM against the video (9.1 dB / 0.35) is no
longer meaningful, because the room is deliberately not reproduced. Compare the desk region, or use
`environment="photo"`. PSNR/SSIM barely move with the parse. It changes small objects, and most pixels are desk and room.
What it fixes is the objects the robot handles and the cameras look at closely.

`render/replay.py` re-renders a rollout along the phone's own smoothed camera path, next to the real
video. This is the most direct visual check of how faithful the twin is.

Honest limits on this video:
- Transparent bottles and the tops of cans are poorly reconstructed (MVS has nothing to match on a
  clear bottle).
- Overlapping cylinder colliders from mask bleed made some objects unstable. Autofix now freezes
  anything that still moves after its fixes, so the robot's scene starts calm. The agent loop is the
  place to give those objects better colliders.
- People who stood still for the whole capture survive the median and appear in the backdrop.
- Close-up onboard views (especially the wrist camera looking straight down onto a can) still show
  photogrammetry artefacts. `scene/backdrop.py` has an experimental `refine_cylinder` (photo-consistency
  search over the axis) plus `textured_cylinder` (median-of-views can skin), but they are not wired in
  yet: the axis is still off by a centimetre or two, so the skin picks up desk colour.
- MVS recovers only the lower half of a shiny can. At true scale the can's collider is the class
  minimum (11 cm) and its visual is the ragged lower half; close-up wrist views show this.

## Real capture (GPU)

```bash
uv pip install -e ".[recon,collision,agent,enhance]"
uv pip install "git+https://github.com/facebookresearch/map-anything"   # default backend
uv pip install "git+https://github.com/facebookresearch/vggt"           # optional, not metric
uv pip install -e ".[splat]"                                             # optional, gsplat
export ANTHROPIC_API_KEY=...   GEMINI_API_KEY=...   # or OPENAI_API_KEY for --backend openai

realsim all kitchen.mp4 --run runs/kitchen --enhance-backend gemini
```

How to film it: walk slowly around the work surface with the camera held upright, keeping the
surface in view, plus some floor and a pass from higher up. 20–60 s is plenty. With VGGT, pass
`--table-height 0.74` (measured, with the floor in view) or `--scale`. Model ids are configurable:
`REALSIM_GEMINI_MODEL`, `REALSIM_OPENAI_MODEL`, and `REALSIM_COSMOS_CMD` (see
`enhance/backends/cosmos.py`). Custom tasks: `realsim tasks --tasks configs/tasks.example.yaml`.

## Results on the synthetic capture

Measured here on 2 CPUs, 48 keyframes, end-to-end `realsim all` in 3.5 min:

- Table height 0.741 m (true 0.740). Footprint 1.19 × 0.72 m (true 1.20 × 0.70). All 4 legs found within ~1 cm.
- All 5 objects found. Can: cylinder r = 0.034 m (true 0.033). Book and cereal box within ~1.5 cm. The wall and cabinet obstacles came out as correctly sized boxes.
- Validation: 0 issues. Nothing moves in the settle test. URDF and MJCF agree. Render vs video: PSNR 20.3 dB, SSIM 0.79, depth error 0.7%, silhouette IoU 0.85–0.95.
- Pick-and-place: success, 3–7 mm placement error, nothing else disturbed. IK tracking under 6 mm.
- Enhancement composite: 85% (head) and 78–87% (wrist) of scene pixels come from real video frames.

## What is and isn't verified

**Run and tested here (CPU):** the COLMAP + MiDaS real-video backend (on the kitchen video), the Google Robot and Panda, keyframes, alignment, TSDF, segmentation, object modelling, CoACD,
texture baking, URDF/MJCF, every validation check, autofix, every agent tool (called directly),
robot composition, IK, tasks, recording, reprojection, flow propagation, the classical backend and
the CLI.

**Written against current APIs but not run here (needs GPU or API keys):** the MapAnything and
VGGT backends, gsplat training and hybrid rendering, the Gemini, OpenAI and Cosmos backends, and
the live Claude loop (its tools are tested; the conversation itself is not). Expect small API-drift
fixes on first use, MapAnything's output keys and Cosmos's spec format in particular.

## Design notes

- **One source of truth.** The agent, autofix and people all edit `scene.json`. URDF and MJCF are
  always regenerated from it, so every fix can be diffed and replayed.
- **Photo-textured, not guessed.** The hackathon version had a vision model estimate box sizes from
  a few frames. Here, geometry comes from multi-view metric depth and appearance comes from the video
  pixels. Baked materials are mostly emissive, so the real lighting shows through while MuJoCo lights
  still cast the robot's shadow.
- **Agent sees what you would.** The agent compares the sim against the real frames from the exact
  camera poses and gets numeric checks alongside. Judgement calls (labels, masses, merged or split
  objects, roles) are its job; deterministic fixes are not.
- **Enhancement is anchored to reality.** The image model gets real pixels already reprojected into
  the robot's view, plus the matching reference frames. It repairs rather than invents, and
  keyframing plus residual flow propagation keeps it temporally stable.

## Known limitations and next steps

- Objects are 2.5D solids, so overhangs (mug handles, chair seats) fill down to the support.
  2D instance masks (e.g. SAM 3) lifted to 3D would separate touching objects better than geometric
  clustering. The reconstruction contract already allows adding them.
- Far floor and walls are the noisiest geometry. The splat background is the fix for photorealism
  there.
- Lighting is a fixed key and fill light. Estimating light direction from the video's shadows would
  make robot shadows match.
- The controller is scripted. `Rollout` is the place to plug in a learned policy that reads the
  onboard cameras, and the same outcome checks score it. Mobile bases (Menagerie's Stretch or
  TIAGo) need only a new `RobotDef`.
- Running the scene on Isaac via Antioch, as the hackathon did, is a URDF import away.

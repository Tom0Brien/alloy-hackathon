# Scene interface: reconstructed desk → evaluation

**Status:** 1.0. The capture tool in `capture/` (merged from `feature/scene-variations`) writes this format:
semantic classes, desk height as `desk_eval:floor_z`, and capture metadata. Earlier revisions were based on
its first output, `workspace.usda` (see [Prototype review](#prototype-review-workspaceusda)).
The evaluation side is implemented: `pipeline ingest` (`pipeline/ingest.py`), the `scene_check` scenario, and
`clutter` / `obstacle` support in both robot scenarios. The prototype runs end to end from
`captures/workspace_proto/` with its sidecar.

## Who owns what

```mermaid
flowchart LR
    subgraph R[Reconstruction pipeline]
        A[Phone photos / video] --> B[Geometry<br/>fitted boxes, mesh or splat]
        B --> C[Metric scale, floor alignment]
        C --> D[Segment and label objects]
        D --> E[scene.usda<br/>+ optional visuals]
    end
    subgraph V[Evaluation pipeline - this repo]
        E --> F[pipeline ingest<br/>validate, normalise, add physics + task tags]
        F --> G[antioch asset push]
        G --> H[clear_desk / clear_desk_mobile on Antioch]
        H --> I[Per-can verdicts, video, telemetry]
    end
```

**Reconstruction owns** looking right and being metrically correct: geometry, scale, gravity, what each object is,
which objects are separate. **Evaluation owns** physics and the task: masses, the bin, the robot and the task tags.
A capture never has to know which robot or task will run on it.

## The handoff: one USD file

The reconstruction pipeline writes **one `.usda` (or `.usdz`) per captured desk**. Everything we need is in that
file: geometry as prims, and labels and capture metadata as `customData`. Extra files are optional:

```
desk-07.usda           required: the scene (structure and metadata below)
desk-07/visuals/...    optional: meshes, splats or textures it references (or pack them into a .usdz)
desk-07/preview.jpg    optional: one photo of the real desk, shown next to sim results
```

### File-level requirements

| Requirement | Why | Prototype |
| --- | --- | --- |
| `defaultPrim` set; everything under it | `antioch.load_asset` references the default prim only | ✅ `/Workspace` |
| `upAxis = "Z"`, `metersPerUnit = 1` | Every threshold in the task is in metres | ✅ |
| Self-contained: no absolute paths; referenced files ship alongside (or packed in `.usdz`) | External paths do not resolve on the cloud session | ✅ (no references) |
| **Floor at z = 0**, gravity-aligned to within 1° | Cans fall under gravity; our ground plane is at z = 0 | ❌ desk top is at z = 0, floor unknown |
| Metric scale to about 1 % | A 53 mm can in an 80 mm gripper leaves 13 mm per side | ❓ laptop looks too small (see review) |
| Transforms are rotation + scale + translation only (no shear) | We fit collision boxes and footprints from them | ✅ |
| ≤ 200 MB | Upload and per-run download time | ✅ |

### Prim structure

```
/Workspace                          defaultPrim, Xform; capture metadata in customData (below)
  /Floor                            optional; a box or plane at z = 0 (we add one if missing)
  /Desk                             semantic:role = "support"
    /Top                            collision box of the desktop; top face = desk height
    /Leg_0 … /Leg_3                 optional legs (or a solid box under the top)
  /Clutter                          fixed things ON the desk the arm must avoid (laptop, monitor, mug)
    /Laptop                         semantic:role = "clutter", semantic:class = "laptop"
      /Base, /Screen                collision boxes
  /Objects                          things the robot moves; one prim per object
    /Can_0                          semantic:role = "target", semantic:class = "can"
  /Obstacles                        fixed things ON THE FLOOR the base must avoid (chair, wall, cabinet)
  /Visual                           optional: meshes or splats for looks only, no physics
```

The group names (`Desk`, `Clutter`, `Objects`, `Obstacles`, `Visual`) are a convention that makes files easy
to read. What we actually key on is the `semantic:role` label, so a different layout works as long as each prim
is labelled.

### Per-prim labels (`customData`)

| Key | Values | Required |
| --- | --- | --- |
| `semantic:class` | lower-case: `desk`, `can`, `bottle`, `laptop`, `mug`, `chair`, `bin`, … (the capture tool uses a fixed category list) | **yes**, on the top prim of each object (an assembly's group) |
| `semantic:role` | `support` (the desk), `target`, `clutter` (fixed, on the desk), `obstacle` (fixed, on the floor), `goal` (a real bin to use), `visual` (looks only) | on the desk (`support`); optional elsewhere |
| `semantic:confidence` | 0–1 | recommended |
| `semantic:instance` | stable id, e.g. `can_0` | recommended for targets |

### Geometry by role

| Role | What to write | Physics |
| --- | --- | --- |
| `support` | Box(es) whose top face is the desk surface; legs optional | `PhysicsCollisionAPI`, static (no rigid body) |
| `clutter` | One or a few boxes fitted to the object (the prototype's laptop is exactly right) | `PhysicsCollisionAPI`, static |
| `obstacle` | A box from the floor up to the object's height | `PhysicsCollisionAPI`, static |
| `target` | A `Cylinder` (cans, cups, bottles) or `Cube` (boxes) at the object's centre; **its own prim, removed from any static geometry** | `PhysicsRigidBodyAPI` + `PhysicsCollisionAPI` + `PhysicsMassAPI` (mass if known; we default cans to 15 g) |
| `goal` | Only if a real bin should be used: its walls as boxes, plus `task:goal_min`/`task:goal_max` for the inside | static |
| `visual` | Meshes or splats | **no** physics APIs |

**Targets need their transform as `xformOp:translate`, `xformOp:orient` (or `rotateXYZ`), `xformOp:scale`**,
not a single `xformOp:transform` matrix: the evaluation moves targets for its randomised trials by editing the
translate op. Fixed prims (desk, clutter, obstacles) may keep `xformOp:transform`.

**Targets are the evaluation's choice, not the capture's.** The reconstruction says what each object *is*
(`semantic:class`). Ingest decides what the robot should move from the class: `--targets can` by default,
matched by whole word, so `red_bull_can` is a can and `candle` is not. Other labelled objects become `clutter`
on the desk or `obstacle` on the floor by position. An explicit `semantic:role` still overrides this.

### Capture metadata (`customData` on the default prim)

```usda
def Xform "Workspace" (
    customData = {
        string "desk_eval:schema" = "desk-eval/scene@1"
        string "capture:id" = "2026-12-05T10:42-desk-07"
        string "capture:tool" = "workspace-fit 0.1 (phone RGB, 84 frames)"
        string "capture:time" = "2026-12-05T10:42:00+11:00"
        dictionary "scale_check" = {
            string reference = "A4 sheet, long edge"
            double true_m = 0.297
            double measured_m = 0.295
        }
        double2[] "floor_bounds" = [(-2.0, -1.8), (2.4, -1.8), (2.4, 1.55), (-2.0, 1.55)]
    }
)
```

| Key | Required | Notes |
| --- | --- | --- |
| `desk_eval:schema` | yes | Lets us reject files written for a different version of this spec |
| `desk_eval:floor_z` | if the floor is not at z = 0 | Where the floor is in the file's frame. The capture tool writes `-desk height` (its desktop is at z = 0), from the height entered in its UI |
| `capture:id`, `capture:tool`, `capture:time` | yes | Every evaluation result carries these back to the scan |
| `scale_check` | strongly recommended | A known object measured in the reconstruction; its error is reported with every result |
| `floor_bounds` | for mobile robots | Free floor polygon (z = 0); the robot and bin stay inside it |

Gaussian splats are fine as `visual` prims. Known caveat: Isaac's Replicator cameras may return empty images for
splat scenes, which only matters once the robot uses camera perception (it currently reads poses from the sim).

### Optional sidecar: `<name>.ingest.json`

For things the reconstruction cannot know, or while a capture is missing fields, a small sidecar next to the
USD fills them in. Values in the USD take priority.

```json
{
  "desk_height": 0.74,
  "roles": {"/Workspace/Desktop": "support", "/Workspace/LaptopBase": "clutter", "/Workspace/LaptopScreen": "clutter"},
  "targets": [{"class": "can", "position": [0.25, 0.75], "radius": 0.0265, "height": 0.135, "mass": 0.015}],
  "robot": {"type": "franka_pedestal", "mount": [-0.15, 0.6]},
  "bin": {"surface": "desk", "center": [0.2, 0.25], "inner_size": [0.22, 0.22]}
}
```

Positions are in the capture's frame. `robot` and `bin` use the same fields as `specs/*.json`, and are where the
evaluation, not the capture, decides the task.

## What `pipeline ingest` does

```
uv run python -m pipeline ingest desk-07.usda                     # validate + build; report in build/<name>.ingest.json
uv run python -m pipeline ingest desk-07.usda --check             # + publish and run scene_check
uv run python -m pipeline ingest desk-07.usda --eval --seeds 3    # + evaluate the robot if the scene is sound
    [--sidecar desk-07.ingest.json]   # default: <capture>.ingest.json next to the capture, if present
    [--robot compact_franka]          # default: the sidecar's robot.type, else franka_pedestal
```

Exit codes: 0 success, 1 scene check or evaluation failed, 2 capture rejected (the message names the prim or
field). Outputs in `build/`: `<name>.usda` (flattened, self-contained), `<name>.spec.json` (the derived task in
`specs/*.json` format) and `<name>.ingest.json` (roles and their sources, the normalising transform, sizes, warnings).

1. **Validate.** Check the file-level requirements, then assign roles: from `semantic:role`, else the sidecar's
   `roles`, else a name heuristic (`desk|desktop|table` → support, anything else resting on it → clutter, with a
   warning). Sanity-check the contents: desk height 0.3–1.1 m, target sizes plausible, targets on the desk top
   (±1 cm), nothing overlapping, object sizes within class priors (e.g. a laptop base is 0.25–0.40 × 0.17–0.28 m).
   A failure names the prim and field.
2. **Normalise the frame.** Reference the capture under `/Scene/Capture`, transformed so the floor is at z = 0
   (using `desk_height` if the capture has no floor), the desk is centred at the origin, and its edges lie along
   X/Y. Our scenarios assume that frame. The capture file is never modified.
3. **Complete the physics.**
   - Add a floor if missing, and legs under a floating desktop.
   - Make each target a rigid body with mass, converting a matrix transform to translate/orient/scale.
   - Turn off physics on anything labelled `visual`.
4. **Place the goal and robot** if neither the USD nor the sidecar does. A pedestal goes beside the desk's −X
   edge with a desk bin at the nearest clear spot within reach. A mobile robot's start and a floor bin go at the
   nearest free floor spots to default positions: clear of the desk, obstacles and each other, and inside
   `floor_bounds` when given.
5. **Tag the task contract.** The same tags `pipeline/build_scene.py` writes today:
   - `task:role` = `support`, `target` (plus `task:index`), `goal` (plus `task:goal_min`/`task:goal_max`),
     `robot_base` (plus `task:robot`)
   - new: `clutter` and `obstacle`
6. **Emit a spec** (`build/<name>.spec.json`) in the `specs/*.json` format. It goes through the same reachability
   validation as hand-written specs, so an unreachable can is rejected before any compute is spent.
7. **Flatten, package and push.** Write a self-contained `build/<name>.usda` (or `.usdz` with visuals) and
   publish it as `desk-eval/<name>@sha-<hash>`.
8. **Evaluate** with `clear_desk` / `clear_desk_mobile`, chosen from the robot type.

## Acceptance checks for a delivered scene

Before evaluating robots on it, ingest runs a short `scene_check` scenario on Antioch, extending the starter's
workcell check.

| Check | Pass when |
| --- | --- |
| Desk supports objects | Probe cubes dropped on a grid over the desk top settle at the desk height ± 5 mm |
| Targets are stable | Each target moves < 1 cm and tilts < 5° over 2 s with no robot present |
| Clutter is fixed | Clutter boxes do not move and no target starts inside one |
| Scale | `scale_check` error < 1 % (reported, not re-measured in sim) |
| Robot start is free | Base footprint clear of the desk, clutter and obstacles |
| Visual alignment | `preview.jpg` beside a render from the same viewpoint, for a human to look at |

A scene that fails these gets a "scene problem" verdict rather than a robot failure. That is the
"is it the robot or the world?" split.

## Prototype review: `workspace.usda`

The first output, measured with USD (`pxr`):

| Prim | Size (m) | Pose | Physics |
| --- | --- | --- | --- |
| `Desktop` | 0.80 × 1.20 × 0.03 | spans x 0–0.8, y 0–1.2; **top face at z = 0** | static collider |
| `LaptopBase` | 0.27 × 0.11 × 0.018 | centre (0.65, 0.22), on the desk, turned 89.75° | static collider |
| `LaptopScreen` | 0.27 × 0.20 × 0.007 | leaning back 10° (lid open ~100°); bottom edge on the base's hinge edge to < 1 mm | static collider |

**Already right:** default prim, Z-up, metres, no shear, desk axis-aligned, laptop parts consistent with each
other, static box colliders fitted to objects. Boxes are exactly what we need for collision.

**Needed, in priority order:**

| # | Gap | Ask | Blocks |
| --- | --- | --- | --- |
| 1 | The desk top is at z = 0; no floor, no desk height | Put the floor at z = 0 (desk top at its real height), or give `desk_height` in the sidecar | Everything: our ground plane would sit level with the desktop |
| 2 | No movable objects | Add each can (or cube) as its own prim with size, rigid body and translate/orient/scale ops | The task: there is nothing to clear |
| 3 | Roles only implied by prim names | Add `semantic:role` and `semantic:class` to each prim | Ingest without hand-written mappings |
| 4 | Laptop is unlabelled clutter | Label it `clutter` (class `laptop`) | Arm safety: the screen top is 21.6 cm above the desk and a carried can's bottom is only 18 cm up, so a carry path over the laptop would hit it |
| 5 | Laptop base is 11 cm deep (a 13" laptop is ~30 × 21 cm) and 27 cm wide | Check the fit (keyboard occluded?) and add a `scale_check` | Trust in the geometry |
| 6 | No capture metadata | Add `capture:id`, `capture:tool`, `capture:time` | Traceability of results |
| 7 | No floor bounds or floor obstacles | Add `floor_bounds` and `obstacle` boxes | Mobile robots only |
| 8 | Boxes only | Fine for now. If meshes or splats come later, put them under `/Visual` with no physics | Looks only |

Until 1–4 arrive, the sidecar above makes the prototype usable as-is: it supplies the desk height, the role
mapping, three cans, a pedestal Franka and a desk bin.

## Evaluation-side support

Implemented:

- `pipeline ingest`, the file checks, role assignment, frame normalisation, class size priors, and the sidecar.
- `clutter` role:
  - `discover()` collects clutter boxes;
  - both scenarios carry cans 5 cm above the tallest clutter;
  - the desk-mounted Franka lowers into the bin only once over it;
  - a "no clutter contact (proxy)" check fails a run if the hand, fingertips or a can enters a clutter box. This
    is the README's original "zero laptop contact" criterion.
- `obstacle` role: `clear_desk_mobile` routes around obstacles and reports the base's closest approach to them.
- `scene_check` scenario, run by `ingest --check` / `--eval` and by `python -m pipeline check <spec>`.

Not yet:

- A captured bin (`semantic:role = goal`) is not used; ingest places its own and says so.
- Targets are rigid stand-ins (cylinders); a segmented visual for each target is not attached yet.
- `discover()` takes the desk rectangle from the support prim's bounding box, so a labelled support with stray
  geometry would widen it. Label only the desktop (and legs) as support.

## To agree with the reconstruction pipeline

1. **Floor:** can the output put the floor at z = 0, or should we always take `desk_height` from a sidecar?
2. **Targets:** can you emit each can as its own labelled prim, cut out of any static geometry?
3. **Labels:** can you write `semantic:role` / `semantic:class` (from your detector), or should we keep a name
   mapping?
4. **Metric anchor:** phone LiDAR, a known object (A4 sheet), or an AprilTag? The laptop's size suggests scale
   or fitting needs checking.
5. **Visuals:** boxes only for the demo, or meshes or splats under `/Visual` too?
6. **Bin and floor:** use a real bin from the capture, or always place ours? Will captures include floor space
   for the mobile robot?

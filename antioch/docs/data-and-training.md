# Demonstrations and training

The SO-101 collection and export workflow on this page is optional. For general
Antioch setup and usage, use the [Antioch Console docs](resources.md#antioch-console-documentation).

## Save simulated demonstrations

Use `b` / `e` in [live teleop](so101.md#live-leader-to-simulation) to begin and save
each episode. Use `r` between attempts to reset the cube. Saved episodes are
attached to the scenario as `demonstrations.zip`; download it after the run:

```bash
uv run antioch scenario download RUN_ID --artifact demonstrations.zip \
  --output outputs/demonstrations.zip
uv run python -m zipfile -e outputs/demonstrations.zip outputs/demonstrations
```

Each `.npz` contains arrays readable with `numpy.load(path, allow_pickle=False)`:

| Field | Meaning |
| --- | --- |
| `state` | Measured six-joint state **before** the action, radians |
| `action` | Absolute six-joint position target applied next, radians |
| `cube_position` | Measured object world position before action, meters |
| `sim_time` | Physics time, sampled every two 60 Hz steps (30 Hz) |
| `wall_time` | Actual elapsed wall time; rendering/network latency may slow the simulation |
| `metadata` | JSON string with model/version, DOF order, units, source and seed |

Gripper values in these arrays are radians for its revolute DOF, not physical
jaw width. The source is `physical-leader` or `synthetic`; observations are always
simulated. Data is state-based, with privileged object pose and no camera images.
It cannot directly train a vision policy or be deployed to a real follower
without a suitable observation/action adapter and physical validation.

Reset, discard, disconnect, stale input, invalid targets, or stopping before
saving drops the unfinished episode. Save means the operator kept an attempt;
it does not establish a successful grasp. Review and select successful episodes
for your task before training. Keep evaluation episodes separate from training.

## Export a local LeRobot dataset

Install the optional dependencies once with `uv sync --locked --extra hardware --extra dataset`.
The converter uses the pinned LeRobot 0.6.1 dataset API and never uploads files:

```bash
uv run --no-sync python -m so101.export_lerobot \
  outputs/demonstrations/episode-*.npz \
  --root data/lerobot/my-task --repo-id local/my-task \
  --task "Move the cube into the target area"
```

Use a new output directory each time. The exporter rejects mixed model versions,
units, source types, nonuniform simulation samples, and synthetic data by default.
Use `--allow-synthetic` only for a separate pipeline-test dataset.

LeRobot features are `observation.state` (6 joint angles + cube XYZ) and `action`
(6 target angles). `alloy-provenance.json` preserves the input conventions and
sources. This state-based dataset is suitable for experimenting with a compatible
state policy; it is not a camera dataset.

## Training paths

- **Imitation learning:** collect multiple reviewed demonstrations with varied
  initial object positions, split by episode, and follow the
  [LeRobot imitation-learning guide](https://huggingface.co/docs/lerobot/il_robots)
  and [dataset guide](https://huggingface.co/docs/lerobot/lerobot-dataset-v3).
  Configure the policy for the actual features above. Vision policies require
  synchronized camera observations; collect these with LeRobot's physical
  camera/record workflow or extend the simulator with a camera writer.
- **Simulation RL / imitation:** start a separate Isaac Lab 3.0 project using
  [Antioch's engine guide](https://console.antioch.com/docs/simulation-capabilities/engines/isaac-lab-3-0)
  and the [Isaac Lab environment tutorials](https://isaac-sim.github.io/IsaacLab/main/index.html).
  Define observations, action scaling, rewards, resets, limits and evaluation
  conditions for your task. The live teleop scenario is not a vectorized Lab environment.
- **Sim-to-real calibration:** use the physical JSONL recorder and 120 Hz replay
  to compare measured responses. That format contains no RGB and differs from
  both the episode NPZ format and LeRobot datasets.

This repository supplies capture, export and replay building blocks, not a trained
SO-101 policy or a claim of successful sim-to-real transfer. Keep model changes,
training configurations, seeds, dataset lineage and evaluation artifacts in your
own project so results can be reproduced.

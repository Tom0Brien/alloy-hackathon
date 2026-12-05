# Data contract

All files are newline-delimited JSON. Input begins with a `header`, continues
with `sample` rows, and ends with an `end` row. A partial file or acquisition
error is rejected by the replay; a clean Ctrl-C stop can be replayed if it
contains samples. The loader also rejects non-finite values, invalid gripper
targets, incompatible units/order, and backwards timestamps.

## Physical or mock input: `so101-calibration-v1`

- Joint order: shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll,
  gripper. Dictionary keys use LeRobot's `.pos` suffix.
- Five arm joints are degrees; gripper is normalized 0–100.
- Header: format, units, keys, initial measured observation, requested rate,
  UTC creation time, and metadata. `metadata.source` is `physical` or `synthetic`.
- Physical metadata includes LeRobot version, calibration IDs/data, PID
  coefficients, and the relative-target limiter. Mock metadata names its mock model.
- `requested`: leader's desired targets.
- `command`: targets actually sent, as returned by LeRobot after limiting.
- `command_t_s`: monotonic elapsed time when `send_action` returns. It is a
  host-side send-completion estimate, not a motor execution timestamp.
- `observation`: measured follower positions from the subsequent serial read.
- `observation_t_s`: elapsed time when that read returns. The two timestamps
  are intentionally different; nominal `1/hz` is not a measurement clock.
- Initial observation is read immediately before time zero. Begin at rest;
  initial joint velocities are not recorded.
- End row: sample count and `completed`, `stopped`, or `error` status.

## Simulation output: `so101-sim-state-v1`

Header records input provenance, SHA256, asset pin, physics period, and mapping.
Each state row contains `sim_t_s`, `position_rad`, `velocity_rad_s`, `target_rad`,
`target_applied_at_s`, `command_index`, and `observation` converted back to the
input units. Lists use the same six-joint order, not arbitrary USD DOF order.
For the gripper, raw position/velocity are radians and rad/s; the converted
observation is percentage open. Measured gripper overshoot is not clipped.

The initial state row is at zero. Subsequent rows are measured **after** one
physics step. The target in that row was selected at `target_applied_at_s`
**before** that step. `command_index=-1` means holding the initial pose before
the first recorded command. Commands are applied on the first physics tick
at or after their recorded time, with less than one physics tick quantization.
If several commands fall between ticks, only the newest target survives at
the next tick; the default capture rate is below the 120 Hz physics rate.

## Modeling assumptions to verify

The default joint mapping is inherited from the public example: arm degrees
convert directly to radians; gripper 0–100 maps to the asset's lower–upper
joint range. Check joint signs, zero offsets, gripper direction, and limits on
the supplied pair. Targets outside USD limits are refused rather than silently
clipped. A mapping mismatch is a setup problem to resolve before fitting dynamics.

The initial pose is set once and velocity is assumed zero. The rest of the
rollout uses physics drive targets and real simulator readback. Camera images,
torques, Cartesian ground truth, and policy actions are not provided. Your
project defines resampling/alignment, metrics, data splits, fitted model,
and validation experiments.

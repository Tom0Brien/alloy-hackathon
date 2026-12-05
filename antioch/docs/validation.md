# Validation status

The starter was checked on **29 November 2026** with Antioch **0.5.748**,
Isaac Sim **6.0.1**, Python **3.12**, and optional LeRobot **0.6.1**.
These historical results apply to the tested examples, not every catalog asset
or physical arm. The current SDK pin is **0.6.21**; the engine image remains
**0.5.748**. See the SDK upgrade checks below.

| Area | Checked |
| --- | --- |
| Local setup | Locked environment, 16 behavioral tests, Ruff, and scenario discovery |
| Cloud simulation | Falling cube; SO-101 loading, joint motion, and rendered image |
| Replay | Synthetic recording replayed through physics with finite measured joint states |
| Teleoperation and data | Mock leader through authenticated tunnel; saved episode exported to a local LeRobot dataset with 9 state values and 6 actions |
| Catalog packages | Stored digests and local USD/dependency inspection; per-asset limitations are in [assets.json](../assets.json) |

**Physical leader/follower hardware has not been tested with this starter.**
Verify calibration, joint directions, limits, and small motions onsite. Synthetic
data checks transport and recording; it does not establish grasp success,
trained-policy performance, or sim-to-real accuracy. The dataset is state-based
and contains no camera observations.

To check your setup, follow [starter setup](onboarding.md#run-the-hackathon-starter)
and then, optionally:

```bash
uv run antioch scenario run so101_model_check --no-stream
```

Inspect the resulting checks, `so101.png`, and trajectory in **Scenarios** in
your Antioch Console. Continue with the [optional SO-101 guide](so101.md) for
replay and live teleoperation. See [data and training](data-and-training.md)
for demonstration collection and export.

## Workcell check (4 December 2026)

`hackathon/so101-workcell@1.0.1` corrects the transform order that compressed
placement offsets in `1.0.0`. It passed 12 checks in Isaac Sim 6.0.1: dimensions,
0.42 m top surface, four leg positions and ground alignment, static colliders,
nine falling cubes settling on the tabletop, an outside control cube falling
to the ground, and two captured views. Front and perspective renders were also
visually inspected. The asset contains only the table; test cubes are separate.

Run the regression check with rendering enabled:

```bash
uv run antioch scenario run so101_workcell_check --stream
```

The default is version `1.0.1`. The run saves `measurements.json`, `front.png`,
and `perspective.png`. Check the results in the console; first-time renderer
startup can take a few minutes. An explicit `--set version=1.0.0` tests the old
asset against the corrected geometry requirements and is expected to fail.

## SDK upgrade check (4 December 2026)

With SDK **0.6.21**, `uv sync --locked`, all 16 local tests, Ruff, and discovery
of all five scenarios passed on macOS. The Dockerfile remains on engine image
**0.5.748**; no new cloud run or Windows execution was performed for this SDK
update. Earlier cloud results above remain tied to their original versions.

Each builder should follow [Update an existing checkout](onboarding.md#update-an-existing-checkout)
and run `uv run antioch setup` once in the repo.

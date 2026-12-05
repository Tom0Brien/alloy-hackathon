# Web app: video to Antioch, initial and adverse scenarios

One page that runs the whole pipeline up to (not including) Alloy training:

1. **Capture** — pick a walkaround video or a photo. Frames are sampled in the browser and reconstructed into a
   tabletop scene by the capture tool's OpenAI vision step (`capture/overlay_server.py`). **Use the example scene**
   skips this step and needs no key.
2. **Layout** — the 3D editor from `capture/overlay`: drag objects or type X, Y and yaw. Every edit is
   re-checked for overlaps and support. **Download USD** exports through the shared `capture/usd_export.js`.
3. **Robot** — `franka_pedestal`, `compact_franka` or `ridgeback_franka` (the pipeline's `ROBOTS`).
4. **Task** — click objects to mark targets (everything else is protected clutter), click to place the goal
   bin and the robot, set the desk height. Quick checks mirror `pipeline/spec.py` (reach, desk edge, clearances).
   Everything is written to the capture's sidecar (`docs/scene-interface.md`).
5. **Simulate** — `pipeline ingest` validates the scene, then `adaptive` designs layout variations (OpenAI, or
   offline). The control is the **initial** scenario and the most extreme variation is suggested as the
   **adverse** one (you can pick others, or several). **Run on Antioch** pushes and evaluates each in turn with
   `python -m pipeline all <spec>`.
6. **Results** — review-camera video for each scenario side by side, verdicts per seed, a height-vs-time plot from
   `trajectory.json`, and downloads of every artifact: the telemetry recording (`.rrd`), the video, trajectories,
   images, the spec and the log. **Download everything** zips the lot. Earlier runs reload from `runs/`.

## Run it (Windows PowerShell or macOS/Linux)

```
uv sync
uv run python scripts/setup_project.py; uv run antioch auth login; uv run antioch setup   # once per checkout
uv run python webapp/server.py
```

Open http://127.0.0.1:8770. Put `OPENAI_API_KEY=sk-...` in `.env` for video reconstruction and the OpenAI
designer; without it the example scene and the offline designer still work.

Open a telemetry file with `uv run rerun outputs/<invocation>/<run>/telemetry.rrd`, or watch it live in the
Antioch console (Scenarios → Telemetry).

**Video:** the scenarios save JPEG frames (`video_frames.zip`). With `ffmpeg` on the PATH (Windows:
`winget install ffmpeg`) the app makes an MP4; without it the frames play in the browser and **Save WebM**
records a clip to download.

## Where things go

| Path | What |
| --- | --- |
| `captures/<name>/scene.usda`, `scene.ingest.json` | the edited scene and its sidecar (roles, desk height, robot, goal) |
| `build/<name>.ingest.json` | the ingest report |
| `runs/<name>-<time>/` | the variation batch (`batch.json`, one spec per variation), logs, `webapp-job.json` |
| `outputs/<invocation>/` | `summary.json` and each run's downloaded artifacts |

Runs go one at a time (one environment, then the next). Each takes as long as the scene push plus the
evaluation; the Simulate page shows the live log.

# Troubleshooting

| Symptom | Check / action |
| --- | --- |
| Sign-in or organization error | Run `uv run antioch auth whoami`; accept the Alloy invite and select its organization. |
| SO-101 asset not found | Check [asset catalog](assets.md); ask an organizer. Do not substitute customer assets. |
| Session quota reached | Inspect your existing sessions and reuse one with `--session`. Release your idle sessions after saving outputs. |
| Multiple sessions / wrong port | Use the same exact session ID for tunnel, scenario, file copy and replay. |
| Bridge never says Connected | Check scenario logs for model/import/port errors; keep terminal 1 forwarding; ensure port 56321 is free. The bridge times out after 60 seconds. |
| No USB port | Check power and data cable; rerun `lerobot-find-port`. Remote Mission Control cannot see local USB. |
| Port busy | Stop other teleop/recording processes; each serial device has one owner. |
| Missing calibration | Use matching `--id` values for calibration and capture; the bridge will not silently recalibrate. |
| Joint target rejected | Verify physical neutral/sign mapping and asset version one joint at a time. Do not mask the mismatch by clipping. |
| No demonstration artifact | Save at least two samples using `b`, then `e`, before stopping. Stale input/reset/disconnect discards partial episodes. |
| Missing replay input | Copy the JSONL to the exact target session; `data/` is not synced. |
| Changed dependencies have no effect | Images are immutable within a session; release/recreate your session after changing its Dockerfile. |
| Scenario passed but task failed | A verdict covers only implemented checks. Replay execution and operator-saved episodes do not prove grasp success or calibration. |

For an organizer, include the run/session ID, SDK version, relevant error output,
asset name/version and the command you ran. Never share credentials or tokens.

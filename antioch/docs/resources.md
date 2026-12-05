# Documentation

## Antioch Console documentation

**Use the documentation inside the Antioch Console directly as your primary
reference for Antioch.** These links open individual sections of those docs;
this repository does not duplicate the platform manual. Sign in after accepting
your email invitation.

| Need | Documentation |
| --- | --- |
| What Antioch does | [Welcome](https://console.antioch.com/docs/quickstart/welcome-to-antioch) |
| Install, authenticate, choose organization | [Install the SDK](https://console.antioch.com/docs/quickstart/install-the-sdk) |
| Develop and sync code | [Local development](https://console.antioch.com/docs/running/local-development) |
| Project services, files, ports | [antioch.yaml](https://console.antioch.com/docs/running/understand-antioch-yaml) |
| Sessions and lifecycle | [Sessions](https://console.antioch.com/docs/platform/sessions) |
| Recorded evaluations | [Scenarios and suites](https://console.antioch.com/docs/scenarios/run-scenarios-and-suites) |
| Results and artifacts | [Review results](https://console.antioch.com/docs/scenarios/review-results) |
| Asset catalog | [Manage assets](https://console.antioch.com/docs/organization/manage-assets) |
| Agent-assisted development | [Set up your agent](https://console.antioch.com/docs/quickstart/set-up-your-agent) |
| Current CLI syntax | `uv run antioch --help`, then each command's `--help` |
| Isaac Lab on Antioch | [Engine guide](https://console.antioch.com/docs/simulation-capabilities/engines/isaac-lab-3-0) |

## External documentation

These are maintained by NVIDIA, Hugging Face, and the robot's authors outside
the Antioch Console. Use them for native simulation APIs, learning frameworks,
and optional hardware workflows.

| Need | Documentation |
| --- | --- |
| Native simulation APIs | [Isaac Sim 6.0.1](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/index.html) |
| Articulation control | [Experimental prim APIs](https://docs.isaacsim.omniverse.nvidia.com/6.0.1/py/source/extensions/isaacsim.core.experimental.prims/docs/index.html) |
| RL / imitation-learning environments | [Isaac Lab docs](https://isaac-sim.github.io/IsaacLab/main/index.html) — choose 3.0-compatible examples |
| SO-101 hardware | [LeRobot SO-101](https://huggingface.co/docs/lerobot/so101) |
| Physical recording / training | [LeRobot imitation learning](https://huggingface.co/docs/lerobot/il_robots) |
| Robot model source | [TheRobotStudio SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) |

Antioch pins the runtime; upstream `main` documentation can move. This starter's
commands are for SDK 0.6.21, Isaac Sim 6.0.1 and LeRobot 0.6.1. Check the pinned
source or installed `--help` when an upstream example differs.

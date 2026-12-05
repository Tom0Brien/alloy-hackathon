# Alloy Robotics Hackathon × Antioch

Antioch lets you develop robotics simulations on your laptop and run them on
cloud GPUs with Isaac Sim or Isaac Lab. Use the console to view simulations,
inspect results, and manage assets. No local GPU or Isaac installation is needed.

## Start here

1. **Accept your email invitation to the Antioch Console** using the invited
   address. Open the [Antioch Console](https://console.antioch.com/?org_id=org_HnzN6KJUhcYpReO2)
   and select **Alloy Robotics Hackathon**. Ask an organizer if your invite is missing.
2. **Use the [documentation inside the Antioch Console](https://console.antioch.com/docs/quickstart/welcome-to-antioch)
   for main onboarding and platform usage.** Start with
   [SDK setup](https://console.antioch.com/docs/quickstart/install-the-sdk) and
   [agent setup](https://console.antioch.com/docs/quickstart/set-up-your-agent).
3. Follow the [hackathon starter setup](docs/onboarding.md) to run the examples
   in this repo, or use your own project with Antioch.

## Assets and robots

- **Alloy catalog:** in the console, open **Assets → Organization**. At the root
  you'll find scenes, robots, props, warehouse kits, and articulated mechanisms
  across several folders—not just `hackathon/`.
- **NVIDIA library:** use Isaac's stock robots, environments, and props directly
  from NVIDIA; the full library is not copied into Alloy.
- **Bring your own robot:** open-source digital twins are welcome. A URDF with
  its referenced meshes is a valid starting point; ask your Antioch-enabled
  agent to convert it to USD and check scale, joints, and physics.

See [Assets and robots](docs/assets.md) for the short catalog, library links,
and an example conversion prompt.

## Choose a project

**SO-101 is optional.** Hardware is not required to participate.

| Goal | Start with |
| --- | --- |
| Run a simulation without hardware | [Starter setup](docs/onboarding.md#run-the-hackathon-starter) and `sim/smoke.py` |
| Control a simulated SO-101 from a physical leader | [Optional SO-101 guide](docs/so101.md) |
| Collect demonstrations or explore training | [Data and training](docs/data-and-training.md) |
| Find simulator and robot APIs | [External documentation](docs/resources.md#external-documentation) |

[Antioch documentation links](docs/resources.md#antioch-console-documentation) ·
[Troubleshooting](docs/troubleshooting.md) · [Validation status](docs/validation.md)

The examples pin Python 3.12, Antioch 0.6.21, Isaac Sim 6.0.1, and optional
LeRobot 0.6.1. Keep downloaded assets, credentials, and generated data out of
commits; see [sources and asset usage](UPSTREAM.md).

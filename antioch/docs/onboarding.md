# Hackathon starter setup

**First accept your email invitation**, sign in to the
[Antioch Console](https://console.antioch.com/?org_id=org_HnzN6KJUhcYpReO2), and
confirm access to **Alloy Robotics Hackathon**. Ask an organizer if access is missing.

Use the **console documentation directly for main onboarding**:
[install and sign in](https://console.antioch.com/docs/quickstart/install-the-sdk),
[set up your agent](https://console.antioch.com/docs/quickstart/set-up-your-agent),
and [local development](https://console.antioch.com/docs/running/local-development).
The steps below configure this repository's examples. Use this checkout in
place of the console quickstart's downloadable starter; keep its locked dependencies.

## Run the hackathon starter

After installing [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
git clone https://github.com/antioch-robotics/alloy-hackathon.git
cd alloy-hackathon
uv sync --locked
uv run python scripts/setup_project.py
uv run antioch auth login
uv run antioch auth switch --org org_HnzN6KJUhcYpReO2
uv run antioch auth whoami
uv run antioch setup
```

`antioch setup` copies the agent skills and MCP configuration into this project.
Each builder should run it once from the repo. If you previously installed the
global Antioch plugin, follow the removal command printed by setup; no manual
plugin installation is needed.

Confirm that `whoami` reports **Alloy Robotics Hackathon**, then run:

```bash
uv run antioch scenario collect falling_cube
uv run antioch scenario run falling_cube --no-stream
```

Open **Scenarios** in the console and find the printed run ID to inspect its
checks and output. This cube example needs no catalog assets. The first build
and startup can take a few minutes.

The setup script gives each checkout a unique project ID and binds it to Alloy.
Keep the generated `antioch.yaml` locally; it is intentionally ignored by Git.
uv installs Python 3.12 if needed. No local GPU, Docker, or Isaac installation
is required. The optional USB/keyboard workflow has not been validated on Windows.

## Update an existing checkout

Pull the latest starter changes, then run these commands from the repo:

```bash
uv sync --locked
uv run antioch setup
```

This installs the exact SDK pin, **0.6.21**, and updates the project agent setup.
If you use the optional hardware or dataset dependencies, include the same
`--extra hardware` / `--extra dataset` options when syncing.

The Dockerfile intentionally retains engine image **0.5.748** with Isaac Sim
6.0.1. SDK 0.6 supports this older image. An engine upgrade is separate and will
follow a successful cloud validation on the new image.

## Develop your project

Follow the console's [development guide](https://console.antioch.com/docs/running/local-development)
and [session guide](https://console.antioch.com/docs/platform/sessions) for running,
syncing, and releasing compute. This starter syncs `sim/` and `so101/`; keep
simulator imports inside scenario functions so discovery works locally.

```bash
uv run pytest -q
uv run ruff check so101 sim examples tests scripts
uv run antioch scenario collect
```

Explore [assets and robots](assets.md), or follow the [optional SO-101 guide](so101.md).
For Isaac Lab, use its [console engine guide](https://console.antioch.com/docs/simulation-capabilities/engines/isaac-lab-3-0)
to configure a separate project; this starter uses Isaac Sim. If current console
examples differ from this pinned SDK, check `uv run antioch COMMAND --help`.

# nines

`run_adverse_scenarios(environment, task, adverse)` runs a task in a photographed environment under
adverse scenarios on Antioch (Isaac Sim) or MuJoCo, checks every case, and writes a report plus
MCAP files for Alloy. Input formats are documented at the top of `antioch_api.py`.

| File | What it is |
|---|---|
| `antioch_api.py` | The API (and command line). Start here. |
| `nines_core.py` | Scenes, worlds, planning, checks. `param_space` / `world_from_z` for the adverse algorithm. |
| `so101_pick.py` | SO-101 inverse kinematics (and the original practice task). |
| `nines_port.py` | Checks that the Isaac and MuJoCo SO-101 models agree (`kin-configs`, `kin-compare`). |

Run from the repo root:

    uv run nines/antioch_api.py test_cases/bench/environment.json test_cases/bench/task.json test_cases/bench/adverse.json --backend mujoco
    uv run nines/antioch_api.py ENV TASK ADVERSE --watch          # on Antioch, streamed to Mission Control

From Python (repo root):

    uv run --with mujoco --with numpy --with matplotlib --with mcap python my_script.py

    from nines import run_adverse_scenarios
    report = run_adverse_scenarios("inputs/environments/bench.json", "inputs/tasks/tube.json",
                                   "inputs/adverse/round1.json", backend="mujoco")

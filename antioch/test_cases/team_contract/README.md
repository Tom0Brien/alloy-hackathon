# Team scene contract → nines

`scene.usda` is the example scene exactly as the web app (`webapp/`) exports it, with its sidecar
`scene.ingest.json` (roles by prim path, desk height, goal bin). No `nines:*` tags: the importer reads the
team contract (`docs/scene-interface.md`): the desk (`support`) is left out, `red_bull_can_1` is the target
(movable), every other object is protected, and the sidecar's bin becomes the goal marker `goal_bin`.

```
uv run nines/usd_import.py test_cases/team_contract/scene.usda --robot-base 0.40,0.0,90
uv run nines/antioch_api.py test_cases/team_contract/scene.usda auto test_cases/team_contract/adverse.json --backend mujoco --robot-base 0.40,0.0,90
```

Expected in MuJoCo: the import and task are as above, and **all three cases fail at `lifted`**: the SO-101's jaws
do not close on a 53 mm can. The same scene with a 32 mm target passes 3/3, so it is the gripper, not the
pipeline. Use a narrower target (or the Franka path in the web app) for a passing demo.

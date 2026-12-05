# test_cases

Hypothetical inputs for testing the pipeline (not real data).

- `smoke/`  one block, one adverse case: the quickest Antioch check
- `bench/`  lab bench (tube, mug, rack; robot base rotated -90 deg), six adverse cases.
            `expected_mujoco.txt` is what MuJoCo gives: compare your Antioch run against it.

`bench/environment_zup.usda` and `bench/environment_yup_cm.usda` are the same bench as USD files (Z-up in
metres, and Y-up in centimetres), to test the USD path:

    uv run nines/antioch_api.py test_cases/bench/environment_zup.usda test_cases/bench/task.json test_cases/bench/adverse.json --backend mujoco

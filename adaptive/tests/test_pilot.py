import io
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from adaptive.adapters.feedback import join_team_results, normalise_feedback
from adaptive.adapters.scene import SceneAdapter
from adaptive.designer import propose_variations
from adaptive.examples.antioch_pilot import check_cached_binding
from adaptive.report import summarise


class PilotTest(unittest.TestCase):
    def test_cached_owner_result_checks_asset_task_and_nested_run(self):
        args = ("e", "rev", "desk-eval/e", "sha-version", "transfer", [])
        old = dict(environment_id="e", policy_version="rev", scene_asset="desk-eval/e", scene_version="sha-version")
        with self.assertRaisesRegex(ValueError, "no run"):
            check_cached_binding(old, *args)
        old["runs"] = [dict(run_id="sample", outcome="passed", results=dict(scene_version="sha-version"))]
        check_cached_binding(old, *args)  # Historical owner envelopes have no explicit task.
        for mismatch in (dict(scene_asset="other"), dict(task="different"),
                         dict(runs=[{"results": {"scene_version": "different"}}])):
            with self.assertRaisesRegex(ValueError, "binding mismatch"):
                check_cached_binding(dict(old, **mismatch), *args)

    def test_structured_transport_and_fail_closed(self):
        folder = Path(__file__).parents[1] / "examples"
        for name in ("inspection", "cooling"):
            scene = SceneAdapter(json.loads((folder / f"{name}.json").read_text())).scene

            def transport(request, timeout):
                body = json.loads(request.data)
                fmt = body["response_format"]["json_schema"]
                self.assertTrue(fmt["strict"])
                props = fmt["schema"]["properties"]["recipes"]["items"]["properties"]
                self.assertEqual(props["factor"]["enum"], sorted(scene.capabilities))
                prompt = json.loads(body["messages"][-1]["content"])
                self.assertEqual(prompt["task"], scene.task)
                key = next(iter(scene.capabilities))
                result = {"recipes": [dict(factor=key, range=scene.capabilities[key]["range"],
                                           rationale="fixture response")]}
                return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(result)}}]}).encode())

            with patch.dict(os.environ, OPENAI_API_KEY="fixture"), patch("urllib.request.urlopen", transport):
                recipes, design = propose_variations(scene, require_openai=True)
                self.assertEqual(design["source"], "OpenAI")
                self.assertEqual(recipes[0]["op"], "translate" if name == "inspection" else "scale_property")
            with patch.dict(os.environ, OPENAI_API_KEY=""), self.assertRaisesRegex(ValueError, "required"):
                propose_variations(scene, require_openai=True)

    def test_all_six_outcomes(self):
        common = dict(environment_id="trial", scene_asset="asset", scene_version="v1", task="transfer", status="completed", success=False)
        binding = dict(environment_id="trial", scene_version="v1", task="transfer", scope="complete_task",
                       independent=True, source="fixture independent assessor")
        reference = dict(binding, kind="reference_execution", status="completed", success=True, equivalent_setup=True, run_id="ref")
        constraint = dict(binding, kind="necessary_constraint", constraint_id="fixture condition",
                          method="measurement", violated=True, value=3.0, bound=2.0, unit="m", required_relation="<=")
        rows = normalise_feedback([
            dict(common, success=True), dict(common, feasibility="feasible", feasibility_evidence=reference),
            dict(common, feasibility="infeasible", feasibility_evidence=constraint),
            dict(common, feasibility="infeasible", reasons=["unreachable"]), dict(common, environment_valid=False),
            dict(common, status="simulator_error"),
        ])
        batch = {"environments": [dict(environment_id="trial", factor="test")]}
        counts = summarise(batch, rows)["adaptive_stress"]["test"]
        for outcome in ("successes", "failure_on_feasible", "environment_infeasible",
                        "failure_attribution_unknown", "invalid_environment", "simulator_error"):
            self.assertEqual(counts[outcome], 1)
        self.assertEqual(counts["eligible_attempts"], 3)
        with self.assertRaisesRegex(ValueError, "duplicate simulation run"):
            join_team_results(batch, [dict(rows[0], run_id="r"), dict(rows[0], run_id="r")])

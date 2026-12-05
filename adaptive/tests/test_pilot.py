import io
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from adaptive.adapters.feedback import join_team_results, normalise_feedback
from adaptive.adapters.scene import SceneAdapter
from adaptive.designer import propose_variations
from adaptive.report import summarise


class PilotTest(unittest.TestCase):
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
        common = dict(environment_id="trial", status="completed", success=False)
        rows = normalise_feedback([
            dict(common, success=True), dict(common, feasibility="feasible", feasibility_evidence="control run"),
            dict(common, feasibility="infeasible", feasibility_evidence="workspace measurement"),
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

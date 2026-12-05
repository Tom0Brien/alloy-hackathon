import json
import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from adaptive.adapters.feedback import normalise_feedback
from adaptive.adapters.scene import SceneAdapter, export_batch
from adaptive.core import adapt_recipes, discover, generate_batch
from adaptive.designer import propose_variations
from adaptive.report import summarise


class LoopTest(unittest.TestCase):
    def setUp(self):
        self.raw = json.loads((Path(__file__).parents[1] / "examples/inspection.json").read_text())
        self.adapter = SceneAdapter(self.raw)
        self.scene = self.adapter.scene
        self.recipes, _ = propose_variations(self.scene, offline=True)

    def generate(self, recipes=None):
        return generate_batch(self.scene, recipes or self.recipes, 18, 200, self.adapter.validate)

    def test_feedback_changes_sampling_with_same_seed(self):
        first = self.generate()
        self.assertEqual(first, self.generate())
        # Labelled test oracle only. A panel close to the marker causes synthetic failure.
        def near(row):
            return row["features"]["distance/marker/panel"] < 0.95
        feedback = normalise_feedback([dict(environment_id=e["environment_id"], policy_version="fixture-v1",
                                            status="completed", success=not near(e)) for e in first["environments"]])
        findings = discover(first, feedback)
        second = self.generate(adapt_recipes(self.scene, self.recipes, findings))
        confounded = [f for f in findings.values() if f["status"] == "confounded"]
        self.assertTrue(confounded)
        self.assertTrue(all("feature" not in f and len(f["competing_features"]) > 1 for f in confounded))
        self.assertNotEqual(first["recipes"], second["recipes"])
        self.assertFalse(any("focus" in r for r in second["recipes"]))
        self.assertEqual(20, sum(not e["changes"] for e in second["environments"]))
        self.assertEqual(self.raw, self.adapter.project([]))
        self.assertEqual(len({e["environment_id"] for e in first["environments"]}), 200)

    def test_attribution_errors_and_held_out(self):
        b = self.generate()
        result = dict(environment_id=b["environments"][2]["environment_id"], status="completed", success=False)
        rows = normalise_feedback([result, dict(result, feasibility="infeasible", feasibility_evidence="workspace control"),
                                   dict(result, status="error"), dict(result, feasibility="feasible", feasibility_evidence="independent path"),
                                   dict(result, environment_id="external",
                                   cohort="representative_held_out", condition="ordinary", success=True)])
        report = summarise(b, rows)
        group = next(iter(report["adaptive_stress"].values()))
        self.assertEqual([group.get(k, 0) for k in ("failure_attribution_unknown","environment_infeasible",
                                             "simulator_error","failure_on_feasible","eligible_attempts")],
                         [3, 0, 1, 0, 3])
        self.assertEqual(report["representative_held_out"]["ordinary"]["success_rate"], 1)
        self.assertEqual(discover(b, rows), {})
        with self.assertRaises(ValueError):
            summarise(b, [dict(rows[0], cohort="representative_held_out")])

    def test_every_failure_backs_off_and_mixed_policies_rejected(self):
        b = self.generate()
        rows = normalise_feedback([dict(environment_id=r["environment_id"], status="completed", success=False,
                                        policy_version="p") for r in b["environments"]])
        updated = adapt_recipes(self.scene, self.recipes, discover(b, rows))
        self.assertTrue(all(r["weight"] < 1 for r in updated))
        self.assertEqual(updated[0]["range"], [v / 2 for v in self.recipes[0]["range"]])
        rows[2]["policy_version"] = "new"
        with self.assertRaises(ValueError):
            discover(b, rows)

    def test_physical_bounds_and_model_contract(self):
        raw = deepcopy(self.raw)
        raw["capabilities"]["ghost"] = dict(entity="absent", op="translate", range=[-1,1])
        self.assertIn("ghost", SceneAdapter(raw).unsupported)
        for xy in ([2, 0], [20, 2]):
            with self.assertRaises(ValueError):
                self.adapter.validate([dict(entity="panel", field="xy", value=xy)])
        with patch.dict(os.environ, OPENAI_API_KEY="placeholder"):
            calls = []
            def respond(payload):
                calls.append(payload)
                return [dict(factor="panel.lateral", range=[-0.5,0.3], rationale="Vary line of sight.")]
            recipes, design = propose_variations(self.scene, request=respond)
            self.assertEqual((design["source"],len(calls),recipes[0]["entity"]), ("OpenAI",1,"panel"))
            rejected, design = propose_variations(self.scene, request=lambda _: [
                dict(factor="panel.lateral", range=[-99,10], rationale="bad bounds")])
            self.assertIn("fallback", design["source"])
            self.assertEqual(rejected, self.recipes)

    def test_team_summary(self):
        run = dict(outcome="ScenarioOutcome.failed", results=dict(cans_cleared=1, cans_total=3, error=None),
                   failures=["none", "tipped", "displaced"])
        rows = normalise_feedback(dict(environment_id="example", runs=[
            run, dict(run, error="simulator crashed"), dict(run, results={}),
            dict(run, results=dict(run["results"], xy_jitter_m=0.03))]))
        self.assertEqual([(r["status"], r["success"]) for r in rows],
                         [("completed",False),("error",None),("unknown",None),("unmatched_layout",None)])

    def test_explicit_property_edit_and_missing_geometry(self):
        raw = deepcopy(self.raw)
        raw["entities"]["panel"]["properties"] = {"mass": 3.0}
        raw["capabilities"] = {"mass": dict(entity="panel", op="scale_property", property="mass",
                                            range=[0.85, 1.05])}
        adapter = SceneAdapter(raw)
        recipes, _ = propose_variations(adapter.scene, offline=True)
        row = generate_batch(adapter.scene, recipes, 5, 2, adapter.validate)["environments"][1]
        emitted = adapter.project(row["changes"])
        self.assertEqual(emitted["entities"]["panel"]["properties"]["mass"], 3.0 * row["parameter"])
        del raw["entities"]["panel"]["properties"]["mass"]
        self.assertIn("mass", SceneAdapter(raw).unsupported)
        raw = deepcopy(self.raw)
        del raw["entities"]["marker"]["size"]
        adapter = SceneAdapter(raw)
        self.assertFalse(adapter.scene.capabilities)
        with self.assertRaisesRegex(ValueError, "unknown placement"):
            adapter.validate([])

    def test_export_preserves_metadata_and_refuses_overwrite(self):
        b = self.generate()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"batch"
            export_batch(self.adapter,b,out)
            row = b["environments"][1]
            raw = json.loads((out/(row["environment_id"]+".json")).read_text())
            self.assertEqual(raw["fixture"],self.raw["fixture"])
            self.assertEqual(raw,self.adapter.project(row["changes"]))
            with self.assertRaises(FileExistsError):
                export_batch(self.adapter,b,out)

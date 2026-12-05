"""Synthetic labels only. The final capture fixture preserves owner geometry and asset IDs."""

import io
import json
import os
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

from adaptive.adapters.feedback import join_team_results, normalise_feedback
from adaptive.adapters.scene import SceneAdapter
from adaptive.core import Scene, generate_batch
from adaptive.designer import propose_variations
from adaptive.evidence import condition_key, empty_ledger, update_ledger
from adaptive.planner import allocate, describe_probe, recommend, review_suggestion


ROOT = Path(__file__).parents[1]


def labels(batch, success):
    return normalise_feedback([dict(environment_id=e["environment_id"], source="hypothetical test oracle",
                                    policy_version=batch["policy_version"], status="completed", success=success(e))
                               for e in batch["environments"]])


def learn(batch, rows):
    scope = dict(scene_key=batch["scene_key"], task=batch["task"], policy_version=batch["policy_version"],
                 controller_mode=None)
    return update_ledger(batch, join_team_results(batch, rows), scope)


def next_batch(adapter, ledger, seed, limit=1):
    plan = recommend(adapter.scene, ledger, 8, limit)
    suggestions, _ = propose_variations(adapter.scene, offline=True)
    recipes = allocate(adapter.scene, plan, suggestions, ledger)
    batch = generate_batch(adapter.scene, recipes, seed, 8, adapter.validate, initial=not ledger["experiments"],
                           experiment=plan, seen=ledger["conditions"])
    batch.update(task=adapter.scene.task, policy_version="fixture-v1", hypothesis_ledger=ledger, experiment=plan)
    return batch


class ExperimentsTest(unittest.TestCase):
    def setUp(self):
        self.adapter = SceneAdapter(json.loads((ROOT/"examples/cooling.json").read_text()))
        self.scene = self.adapter.scene
        self.initial = empty_ledger(self.scene.key, self.scene.task, "fixture-v1")
        self.first = next_batch(self.adapter, self.initial, 30)
        self.factor = self.first["recipes"][0]["factor"]

    def test_initial_exploration_independent_of_task_and_alias_names(self):
        for name in ("inspection", "cooling"):
            adapter = SceneAdapter(json.loads((ROOT/f"examples/{name}.json").read_text()))
            scene = adapter.scene
            first = next(iter(scene.capabilities))
            scene.capabilities["other name for same edit"] = deepcopy(scene.capabilities[first])
            ledger = empty_ledger(scene.key, scene.task, "fixture-v1")
            plan = recommend(scene, ledger, 8)
            keys = [first, "other name for same edit", *scene.capabilities]
            suggestions = [dict(factor=k, range=scene.capabilities[k]["range"], rationale="fixture") for k in keys]
            recipes = allocate(scene, plan, suggestions, ledger)
            self.assertEqual(len(recipes), 2)
            self.assertNotIn("other name for same edit", [r["factor"] for r in recipes])
            self.assertEqual(recommend(scene, ledger, 3)["maximum_factors"], 1)

    def test_all_success_redirects_and_all_failure_diagnoses(self):
        ledger, findings = learn(self.first, labels(self.first, lambda _: True))
        self.assertEqual(findings[self.factor]["status"], "no_observed_weakness")
        successful = next_batch(self.adapter, ledger, 31)
        self.assertEqual(successful["experiment"]["purpose"], "explore")
        self.assertNotEqual(successful["recipes"][0]["factor"], self.factor)
        ledger, findings = learn(self.first, labels(self.first, lambda _: False))
        self.assertEqual(findings[self.factor]["all_failed"], 7)
        diagnostic = next_batch(self.adapter, ledger, 32)
        self.assertEqual(diagnostic["experiment"]["purpose"], "diagnose")
        self.assertFalse(diagnostic["environments"][0]["changes"])
        self.assertTrue(all(a["outcome"] == "failure_attribution_unknown" for c in ledger["conditions"].values()
                            for a in c["attempts"].values()))

    def test_sparse_mixed_observations_and_repeats(self):
        rows = labels(self.first, lambda _: True)[1:3]
        rows.append(dict(rows[0], success=False, run_id="different-attempt"))
        ledger, findings = learn(self.first, rows)
        entry = findings[self.factor]
        self.assertEqual((entry["conditions"], entry["mixed_conditions"], entry["successes"], entry["failures"]),
                         (2, 1, 2, 1))
        self.assertEqual(entry["status"], "inconclusive")
        b = next_batch(self.adapter, ledger, 41)
        self.assertEqual(b["experiment"]["purpose"], "confirm")
        self.assertEqual(len({r["parameter"] for r in b["environments"] if r["factor"]}), 1)
        after, _ = learn(b, labels(b, lambda _: True))
        self.assertEqual(after["hypotheses"][self.factor]["conditions"], 2)
        self.assertEqual(len(after["experiments"]), 2)
        self.assertFalse(after["confirmations"])

    def test_bracket_confirm_and_challenge_on_independent_conditions(self):
        def oracle(e):
            return e["parameter"] is None or e["parameter"] > 0.9
        rows = labels(self.first, oracle)
        ledger, findings = learn(self.first, rows)
        self.assertEqual(findings[self.factor]["status"], "exploratory_association")
        second = next_batch(self.adapter, ledger, 31)
        lo, hi = second["experiment"]["interval"]
        self.assertEqual(second["experiment"]["purpose"], "bracket")
        self.assertTrue(lo < 0.9 < hi)
        self.assertTrue(all(lo < e["parameter"] < hi for e in second["environments"] if e["factor"]))
        after, _ = learn(second, labels(second, oracle))
        third = next_batch(self.adapter, after, 32)
        self.assertEqual(third["experiment"]["purpose"], "confirm")
        self.assertEqual(len(third["environments"]), 8)
        fresh = {condition_key(r["changes"]) for r in third["environments"] if r["factor"]}
        self.assertFalse(fresh & after["conditions"].keys())
        for bit, expected in [(False, "supported_by_fresh_confirmation"), (True, "contradicted")]:
            # The fresh oracle follows or reverses the predeclared direction.
            sign = third["experiment"]["comparison"]["expected_sign"]
            def observed(row):
                return row.get("comparison_arm") == (1 if sign > 0 else 0)
            last, _ = learn(third, labels(third, lambda e: observed(e) != bit))
            check, = last["confirmations"][self.factor].values()
            self.assertEqual(check["counts"], [4, 3])
            self.assertEqual(check["status"], expected)
            self.assertEqual(last["hypotheses"][self.factor]["status"], expected)
        flat, _ = learn(third, labels(third, lambda _: True))
        flat_check, = flat["confirmations"][self.factor].values()
        self.assertEqual(flat_check["status"], "inconclusive")
        replay = dict(third, environments=second["environments"])
        unconfirmed, _ = learn(replay, labels(replay, oracle))
        check, = unconfirmed["confirmations"][self.factor].values()
        self.assertEqual((check["counts"], check["status"]), ([0, 0], "inconclusive"))

    def test_final_capture_competing_explanations_survive_renaming(self):
        fixture = json.loads((ROOT/"tests/fixtures/final-capture-conditions.json").read_text())
        key = fixture["recipes"][0]["factor"]
        worst = min((r for r in fixture["environments"] if r["factor"]), key=lambda r: r["parameter"])
        rows = labels(fixture, lambda e: e != worst)
        ledger, findings = learn(fixture, rows)
        f = findings[key]
        self.assertEqual((f["status"], f["successes"], f["failures"]), ("confounded", 6, 1))
        self.assertNotIn("feature", f)
        self.assertIn("distance/clutter-0/target-0", f["competing_features"])
        self.assertIn("footprint_gap/clutter-1/target-0", f["competing_features"])
        rename = {n: f"new-{20-i}" for i, n in enumerate(f["competing_features"])}
        renamed = deepcopy(fixture)
        for env in renamed["environments"]:
            env["features"] = {rename.get(k,k): v for k, v in reversed(list(env["features"].items()))}
        _, renamed_findings = learn(renamed, rows)
        self.assertEqual(set(renamed_findings[key]["competing_features"]), set(rename.values()))
        scene = Scene(fixture["scene_key"], fixture["task"], fixture["entities"], fixture["capabilities"], [], {})
        plan = recommend(scene, ledger, 8)
        self.assertEqual((plan["purpose"], plan["subject"]), ("discriminate", key))
        recipes = allocate(scene, plan, [], ledger)
        self.assertTrue(recipes)
        self.assertNotIn("target-0.x", [r["factor"] for r in recipes])
        describe_probe(plan, fixture["environments"])
        self.assertFalse(plan["requested_contrast"]["certified_controlled"])
        scene.capabilities = {key: scene.capabilities[key]}
        limited = recommend(scene, ledger, 8)
        self.assertEqual(limited["eligible_factors"], [])
        self.assertTrue(limited["limitations"])

    def test_model_advice_is_bounded_and_unavailable_mechanisms_remain_visible(self):
        ledger, _ = learn(self.first, labels(self.first, lambda e: (e["parameter"] or 1) > 0.9))
        plan = recommend(self.scene, ledger, 8)
        review_suggestion(plan, dict(purpose="diagnose", rationale="guess", unsupported_mechanisms=["ambient humidity"]), ledger)
        self.assertFalse(plan["model_purpose_accepted"])
        self.assertEqual(ledger["hypotheses"]["proposal/ambient humidity"]["status"], "unsupported")
        review_suggestion(plan, dict(purpose="confirm", rationale="fresh comparison", unsupported_mechanisms=[]), ledger)
        self.assertTrue(plan["model_purpose_accepted"])
        self.assertEqual(plan["comparison"]["minimum_per_arm"], 2)

    def test_policy_scope_and_heldout_isolation(self):
        ledger, _ = learn(self.first, labels(self.first, lambda _: True))
        b = next_batch(self.adapter, ledger, 2)
        b["policy_version"] = "other"
        with self.assertRaisesRegex(ValueError, "policy_version"):
            learn(b, labels(b, lambda _: False))
        rows = labels(self.first, lambda _: False)
        rows = [dict(r, cohort="representative_held_out", environment_id="external") for r in rows]
        separated, findings = learn(self.first, rows)
        self.assertEqual(separated["conditions"], {})
        self.assertEqual(findings, {})

    def test_model_receives_scoped_evidence_and_can_propose_a_measured_hypothesis(self):
        ledger, findings = learn(self.first, labels(self.first, lambda e: (e["parameter"] or 1) > 0.9))
        plan = recommend(self.scene, ledger, 8)
        feature = ledger["hypotheses"][self.factor]["feature"]

        def transport(request, timeout):
            body = json.loads(request.data)
            schema = body["response_format"]["json_schema"]["schema"]
            self.assertIn("experiment_suggestion", schema["required"])
            self.assertIn("hypothesis_feature", schema["properties"]["recipes"]["items"]["required"])
            payload = json.loads(body["messages"][-1]["content"])
            self.assertEqual(payload["experiment"]["purpose"], "bracket")
            self.assertEqual(payload["hypothesis_ledger"][self.factor]["failures"], findings[self.factor]["failures"])
            proposal = dict(recipes=[dict(factor=self.factor, range=self.first["recipes"][0]["range"],
                                          rationale="Test whether flow affects thermal margin.", hypothesis_feature=feature)],
                            experiment_suggestion=dict(purpose="confirm", rationale="Check the direction independently.",
                                                       unsupported_mechanisms=[]))
            return io.BytesIO(json.dumps(dict(choices=[dict(message=dict(content=json.dumps(proposal)))])).encode())

        with patch.dict(os.environ, OPENAI_API_KEY="unit-test"), patch("urllib.request.urlopen", transport):
            recipes, design = propose_variations(self.scene, findings, experiment=plan, hypotheses=ledger["hypotheses"],
                                                  require_openai=True)
        self.assertEqual(recipes[0]["hypothesis_feature"], feature)
        review_suggestion(plan, design["receipt"]["experiment_suggestion"], ledger)
        self.assertEqual(plan["purpose"], "confirm")

    def test_alias_after_success_is_not_a_new_mechanism(self):
        ledger, _ = learn(self.first, labels(self.first, lambda _: True))
        self.scene.capabilities = {self.factor: self.scene.capabilities[self.factor],
                                   "alias": deepcopy(self.scene.capabilities[self.factor])}
        plan = recommend(self.scene, ledger, 8)
        self.assertEqual(plan["eligible_factors"], [self.factor])
        recipe, = allocate(self.scene, plan, [], ledger)
        self.assertLess(recipe["range"][1] - recipe["range"][0], 0.6)

    def test_unmeasured_translation_still_has_an_executable_parameter(self):
        scene = Scene("key", "move the beacon", {"beacon": {"xy": [1.0, 2.0]}},
                      {"shift": dict(op="translate", entity="beacon", axis=1, range=[-1, 1])}, [], {})
        ledger = empty_ledger(scene.key, scene.task, "fixture")
        plan = recommend(scene, ledger, 3)
        recipes = allocate(scene, plan, [], ledger)
        batch = generate_batch(scene, recipes, 2, 3, lambda _: None, experiment=plan, initial=True)
        self.assertEqual(len(batch["environments"]), 3)
        self.assertEqual(recipes[0]["hypothesis_feature"], "parameter")

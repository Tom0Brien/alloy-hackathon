import unittest

from adaptive.adapters.feedback import join_team_results, normalise_feedback, outcome_category


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(environment_id="e", scene_asset="a", scene_version="v", task="carry",
                        status="completed", success=False, run_id="policy")
        self.witness = dict(environment_id="e", scene_version="v", task="carry", independent=True,
                            scope="complete_task", source="independent operator", kind="reference_execution",
                            status="completed", success=True, equivalent_setup=True, run_id="reference")

    def assess(self, evidence, **changes):
        row, = normalise_feedback(dict(self.row, feasibility_evidence=evidence, **changes))
        return row

    def test_ik_timeout_and_bad_bindings(self):
        guesses = ["IK failed", dict(self.witness, kind="planner_timeout"), dict(self.witness, run_id="policy"),
                   dict(self.witness, equivalent_setup=False)]
        for key in ("environment_id", "scene_version", "scope", "task"):
            guesses.append(dict(self.witness, **{key: "different"}))
        for guess in guesses:
            with self.subTest(guess=guess):
                result = self.assess(guess)
                self.assertEqual(outcome_category(result), "failure_attribution_unknown")
                self.assertTrue(result["evidence_issues"])
        self.assertEqual(outcome_category(self.assess(self.witness)), "failure_on_feasible")

    def test_conflict_preserves_completed_success(self):
        witness = dict(self.witness, kind="necessary_constraint", method="analytic_bound",
                       constraint_id="minimum opening", violated=True, value=1.0, bound=2.0, unit="m", required_relation=">=")
        result = self.assess(witness, success=True)
        self.assertEqual(outcome_category(result), "successes")
        self.assertTrue(result["evidence_conflict"])
        self.assertEqual(self.assess([witness, self.witness])["feasibility"], "unknown")
        self.assertEqual(outcome_category(self.assess(witness)), "environment_infeasible")
        self.assertEqual(outcome_category(self.assess(dict(witness, value=2.0))), "failure_attribution_unknown")

    def test_timeout_scope_and_asset_only_owner_witness(self):
        self.assertEqual(outcome_category(self.assess(None, status="task_timeout")), "failure_attribution_unknown")
        self.assertEqual(outcome_category(self.assess(None, status="simulator_timeout")), "simulator_error")
        batch = dict(task="carry", environments=[self.row])
        row = self.assess(self.witness, environment_id=None, task=None)
        self.assertEqual(row["feasibility"], "unknown")
        self.assertEqual(join_team_results(batch, [row])[0]["feasibility"], "feasible")

    def test_conflict_across_bound_runs_and_untyped_timeout(self):
        witness = dict(self.witness, kind="necessary_constraint", method="measurement",
                       constraint_id="opening", violated=True, value=1.0, bound=2.0, unit="m", required_relation=">=")
        rows = [self.assess(witness), self.assess(None, success=True, run_id="observed")]
        joined = join_team_results(dict(task="carry", environments=[self.row]), rows)
        self.assertEqual([outcome_category(r) for r in joined], ["failure_attribution_unknown", "successes"])
        self.assertTrue(joined[0]["evidence_conflict"])
        self.assertEqual(outcome_category(self.assess(None, status="timeout")), "unscored")

    def test_unversioned_manifest_cannot_verify_supplied_asset(self):
        rows = [self.assess(self.witness)]
        batch = dict(task="carry", environments=[dict(environment_id="e", factor="probe")])
        self.assertEqual(join_team_results(batch, rows)[0]["feasibility"], "unknown")

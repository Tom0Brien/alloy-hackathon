"""Regressions for a recorded unsupported mechanism becoming executable."""
import unittest

from adaptive.evidence import empty_ledger, reconsider, register, update_ledger


class ReconsiderTest(unittest.TestCase):
    def test_authorised_factor_is_scored_after_reopening(self):
        scope = dict(scene_key="s", task="t", policy_version="p", controller_mode=None)
        ledger = empty_ledger(**scope)
        factor = "prop/asset"
        register(ledger, [], {factor: "no validated edit"})
        caps = {factor: {"op": "scale_property"}}
        reconsider(ledger, caps)
        self.assertEqual(ledger["hypotheses"][factor]["status"], "untested")
        recipe = dict(factor=factor, op="scale_property", entity="asset", rationale="probe the sensor property")
        register(ledger, [recipe])
        env = dict(environment_id="e", factor=factor, parameter=1.2, features={"property/asset/gain":12},
                   changes=[dict(entity="asset",field="gain",value=12)])
        batch = dict(recipes=[recipe], environments=[env], hypothesis_ledger=ledger)
        row = dict(environment_id="e", run_id="fixture-1", status="completed", success=True,
                   source="hypothetical", policy_version="p", cohort="adaptive_stress", feasibility="unknown")
        updated, _ = update_ledger(batch, [row], scope)
        entry = updated["hypotheses"][factor]
        self.assertEqual(entry["prior_limitation"], "no validated edit")
        self.assertEqual(entry["successes"], 1)

    def test_capability_mapping_does_not_resolve_unrelated_prose(self):
        ledger = empty_ledger("s", "t", "p")
        register(ledger, [], {"proposal/add_obstacle": "previously unavailable",
                              "proposal/falling debris": "dynamic interactions unavailable"})
        key = "add_obstacle/box/ref/1"
        caps = {key: {"op": "add_obstacle"}}
        reconsider(ledger, caps)
        matched = ledger["hypotheses"]["proposal/add_obstacle"]
        self.assertEqual((matched["status"], matched["executable_factors"]), ("available_for_testing",[key]))
        self.assertNotIn("successes", matched)
        self.assertEqual(ledger["hypotheses"]["proposal/falling debris"]["status"], "unsupported")
        reconsider(ledger, {})
        self.assertEqual(matched["status"], "unsupported")
        self.assertNotIn("executable_factors", matched)

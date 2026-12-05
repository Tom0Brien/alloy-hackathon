import json
from pathlib import Path
import unittest

from adaptive.adapters.feedback import normalise_feedback
from adaptive.evidence import legacy_findings, update_ledger


class LedgerTest(unittest.TestCase):
    def test_saved_capture_projection_and_idempotent_attempts(self):
        fixture = Path(__file__).parent / "fixtures/final-capture-conditions.json"
        batch = json.loads(fixture.read_text())
        scope = {k: batch[k] for k in ("task", "scene_key", "policy_version")}
        scope["controller_mode"] = None
        factor = batch["recipes"][0]["factor"]
        closest = min((r for r in batch["environments"] if r["factor"]), key=lambda r: r["parameter"])
        rows = normalise_feedback([dict(environment_id=e["environment_id"], run_id=e["environment_id"]+"-test",
                                        policy_version=scope["policy_version"], status="completed", success=e != closest,
                                        source="hypothetical regression") for e in batch["environments"]])
        ledger, findings = update_ledger(batch, rows, scope)
        self.assertEqual(findings[factor]["status"], "confounded")
        self.assertEqual(legacy_findings(findings), {})
        self.assertNotIn("feature", findings[factor])
        replay, _ = update_ledger(dict(batch, hypothesis_ledger=ledger), rows, scope)
        self.assertEqual(replay, ledger)
        bad = dict(rows[0], run_id=rows[1]["run_id"])
        with self.assertRaisesRegex(ValueError, "another condition"):
            update_ledger(dict(batch, hypothesis_ledger=ledger), [bad], scope)

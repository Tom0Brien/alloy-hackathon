"""Hypothetical telemetry exercises binding and sampling only. No simulator run is performed."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from adaptive.adapters.enrichment import configure
from adaptive.adapters.feedback import join_team_results, normalise_feedback
from adaptive.adapters.scene import SceneAdapter
from adaptive.adapters.trajectory import read_successful_reference, restore_reference
from adaptive.core import digest, realise
from adaptive.enrichment import add_reference_regions, bounds_for, contains, trace_hits
from adaptive.evidence import update_ledger
from adaptive.planner import allocate, enrichment_scope, recommend

EXAMPLES = Path(__file__).parents[1] / "examples"


class TrajectoryTest(unittest.TestCase):
    def setUp(self):
        self.adapter = SceneAdapter(json.loads((EXAMPLES/"maintenance-passage.json").read_bytes()))
        self.scene = self.adapter.scene
        configure(self.adapter,json.loads((EXAMPLES/"maintenance-passage.enrichment.json").read_bytes()))
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/"binding.json"
        self.record = dict(samples=[dict(t=0,hand=[-0.2,0.3,0.2]), dict(t=0.1,hand=[1.75,0.3,0.2]),
                                    dict(t=0.2,hand=[1,1.05,0.2])],task=dict(support_top_z=0, support_min_xy=[-3.5,-1.4], support_max_xy=[3.5,1.4]))
        self.binding = dict(frame="registered_scene_z_up_m",run_id="hypothetical-trace",environment_id="nominal",
            scene_asset="fixture/control",scene_version="fixture-bytes",policy_version="fixture-policy",task=self.scene.task)
        self.write_artifact()
        env = dict(environment_id="nominal",scene_asset="fixture/control",scene_version="fixture-bytes",factor=None,
                   changes=[],features={},parameter=None)
        self.b = dict(environments=[env],policy_version="fixture-policy",task=self.scene.task,scene_key=self.scene.key,recipes=[])
        summary = dict(env,policy_version="fixture-policy",source="Antioch fixed-policy run",runs=[
            dict(run_id="hypothetical-trace",outcome="passed",layout_check=dict(verified=True),
                 results=dict(cans_total=1,cans_cleared=1,xy_jitter_m=0))])
        self.rows = join_team_results(self.b,normalise_feedback(summary))

    def write_artifact(self):
        data = json.dumps(self.record).encode()
        self.path.with_name("trajectory.json").write_bytes(data)
        self.binding["sha256"] = hashlib.sha256(data).hexdigest()
        self.path.write_text(json.dumps(self.binding))

    def test_sample_hit_and_persistence(self):
        ref = read_successful_reference(self.path,self.b,self.rows,self.scene)
        scope = dict(scene_key=self.scene.key,task=self.scene.task,policy_version="fixture-policy",controller_mode=None)
        ledger,_ = update_ledger(self.b,self.rows,scope)
        ledger["successful_reference_key"] = digest(ref)
        self.assertEqual(restore_reference(dict(self.b,successful_reference=ref),ledger),ref)
        with self.assertRaises(ValueError):
            restore_reference(dict(self.b,successful_reference=dict(ref,channel="estimated")),ledger)
        self.assertEqual(add_reference_regions(self.scene,ref),2)
        plan = recommend(self.scene,ledger,3)
        enrichment_scope(self.scene,plan,ledger)
        recipe, = allocate(self.scene,plan,[],ledger)
        self.assertEqual(recipe["region"],"observed_hand_samples")
        self.assertEqual(recipe["placement_evidence"]["successful_reference"]["run_id"],"hypothetical-trace")
        key = next(k for k,c in self.scene.capabilities.items() if c.get("reference_sha256") and c["count"] == 2)
        _, edits = realise(self.scene,key,0.75)
        self.adapter.validate(edits)
        for edit in edits:
            self.assertTrue(trace_hits(self.scene,edit["value"]))
            self.assertFalse(contains(*bounds_for(edit["value"]),ref["initial_hand"]))

    def test_failed_misbound_unverified_and_out_of_height(self):
        for change in [dict(success=False),dict(layout_verified=False),dict(source="verbal report"),
                       dict(cohort="representative_held_out"),dict(run_id="different")]:
            with self.assertRaisesRegex(ValueError,"successful"):
                read_successful_reference(self.path,self.b,[dict(self.rows[0],**change)],self.scene)
        self.path.write_text(json.dumps(dict(self.binding,sha256="unverified")))
        with self.assertRaisesRegex(ValueError,"digest"):
            read_successful_reference(self.path,self.b,self.rows,self.scene)
        for s in self.record["samples"]:
            s["hand"][2] = 2.0
        self.write_artifact()
        ref = read_successful_reference(self.path,self.b,self.rows,self.scene)
        self.assertEqual(ref["samples"],[])
        self.assertEqual(add_reference_regions(self.scene,ref),0)

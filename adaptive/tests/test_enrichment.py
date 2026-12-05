"""Offline insertion tests. All feedback and telemetry supplied by tests are hypothetical."""

import hashlib
import io
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from unittest.mock import MagicMock, patch

from adaptive.adapters.enrichment import configure
from adaptive.adapters.scene import SceneAdapter
from adaptive.adapters.feedback import join_team_results, normalise_feedback
from adaptive.core import generate_batch, realise
from adaptive.designer import propose_variations
from adaptive.enrichment import bounds_for, PlacementRejected, validate_box
from adaptive.evidence import empty_ledger, update_ledger
from adaptive.examples.antioch_pilot import check_stage, runtime_layout
from adaptive.planner import allocate, enrichment_scope, recommend

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "adaptive/examples"
PIN = "23e5790b3c52091ec9da6defdf7dfbb07686ab05"


def read(path):
    return json.loads(path.read_bytes())


class PlacementTest(unittest.TestCase):
    def setUp(self):
        self.adapter = SceneAdapter(read(EXAMPLES/"maintenance-passage.json"))
        self.scene = self.adapter.scene
        self.domain = read(EXAMPLES/"maintenance-passage.enrichment.json")
        configure(self.adapter, self.domain)
        self.factor = next(k for k, c in self.scene.capabilities.items() if c["count"] == 2)

    def test_two_boxes_within_region_and_clear_of_each_other(self):
        r = dict(factor=self.factor, range=[0.5, 1.1], rationale="Vary passage clearance")
        batch = generate_batch(self.scene, [r], 33, 8, self.adapter.validate, initial=True)
        self.assertEqual(batch, generate_batch(self.scene, [r], 33, 8, self.adapter.validate, initial=True))
        for row in batch["environments"][1:]:
            out = self.adapter.project(row["changes"])
            self.assertEqual(len(out["entities"]), len(self.scene.entities)+2)
            self.assertEqual(out["task"], self.scene.task)
            self.assertEqual({k:out["entities"][k] for k in self.scene.entities}, self.scene.entities)
            a, b = (edit["value"] for edit in row["changes"])
            self.assertEqual(a["role"],"distractor")
            self.assertEqual(a["motion"],"static")
            self.assertEqual(a["base_z_m"], 0)
            (lo,hi),(bl,bh)=bounds_for(a),bounds_for(b)
            self.assertGreaterEqual(math.hypot(*[max(lo[i]-bh[i],bl[i]-hi[i],0) for i in (0,1)]), 0.08)
            self.assertAlmostEqual(math.dist(a["xy"],self.scene.entities["beacon"]["xy"]),row["parameter"])
        wrong = deepcopy(row["changes"])
        wrong[1]["value"]["xy"] = wrong[0]["value"]["xy"]
        with self.assertRaisesRegex(ValueError,"intersection"):
            self.adapter.project(wrong)
        for name,value in (("size",[0.4,0.4]),("role","target"),("base_z_m",0.1)):
            wrong = deepcopy(row["changes"])
            wrong[0]["value"][name] = value
            with self.assertRaisesRegex(ValueError,"mismatch"):
                self.adapter.validate(wrong)

    def test_model_can_choose_catalog_asset_reference_and_count(self):
        ledger = empty_ledger(self.scene.key, self.scene.task, "test")
        plan = recommend(self.scene, ledger, 3)
        enrichment_scope(self.scene, plan, ledger)

        def api(request, timeout):
            body = json.loads(request.data)
            payload = json.loads(body["messages"][-1]["content"])
            schema = body["response_format"]["json_schema"]["schema"]
            options = schema["properties"]["recipes"]["items"]["properties"]["factor"]["enum"]
            self.assertEqual(options, sorted(plan["eligible_factors"]))
            self.assertEqual(schema["properties"]["recipes"]["items"]["properties"]["hypothesis_feature"]["enum"],
                             ["enrichment/reference_gap_m", "parameter"])
            self.assertIn("enrichment/reference_gap_m", payload["additional_measurements"])
            self.assertEqual(payload["capabilities"][self.factor]["count"], 2)
            reply = dict(recipes=[dict(factor=self.factor, range=[0.55,0.95],
                         rationale="Test the space available to approach the beacon from the passage.",
                         hypothesis_feature="enrichment/reference_gap_m")],
                         experiment_suggestion=dict(purpose="explore",rationale="Probe a new condition.",unsupported_mechanisms=[]))
            return io.BytesIO(json.dumps(dict(choices=[dict(message=dict(content=json.dumps(reply)))])).encode())

        with patch.dict(os.environ,OPENAI_API_KEY="test-only"), patch("urllib.request.urlopen",api):
            proposals, designer = propose_variations(self.scene, experiment=plan, require_openai=True)
        recipe, = allocate(self.scene,plan,proposals,ledger)
        self.assertEqual((recipe["entity"],recipe["count"],recipe["range"]),("beacon",2,[0.55,0.95]))
        self.assertEqual(designer["input"]["experiment"]["purpose"],"explore")

    def test_ranked_insertion_rejects_unchanged_features_individually(self):
        ledger = empty_ledger(self.scene.key, self.scene.task, "fixture")
        plan = recommend(self.scene, ledger, 3)
        enrichment_scope(self.scene, plan, ledger)
        base = dict(factor=self.factor, range=[0.55, 0.95], rationale="Probe local access.")
        invalid = dict(base, hypothesis_feature="distance/beacon/cabinet")
        valid = dict(base, hypothesis_feature="enrichment/reference_gap_m")
        with patch.dict(os.environ, OPENAI_API_KEY="test-only"):
            recipes, design = propose_variations(self.scene, experiment=plan, require_openai=True,
                                                 request=lambda _: [invalid, valid])
            self.assertEqual([r["hypothesis_feature"] for r in recipes], ["enrichment/reference_gap_m"])
            self.assertEqual(design["rejected_proposals"][0]["rank"], 1)
            with self.assertRaisesRegex(ValueError, "rejected 1 insertion"):
                propose_variations(self.scene, experiment=plan, require_openai=True, request=lambda _: [invalid])

    def test_uniform_failure_requests_nominal_diagnosis(self):
        ledger = empty_ledger(self.scene.key,self.scene.task,"fixture")
        ledger["conditions"] = {"baseline":dict(factors={},attempts={"r":dict(outcome="failure_attribution_unknown")})}
        plan = recommend(self.scene,ledger,3)
        enrichment_scope(self.scene,plan,ledger)
        self.assertEqual((plan["purpose"],plan["eligible_factors"]),("diagnose",[]))
        b = generate_batch(self.scene,[],1,3,self.adapter.validate,experiment=plan)
        self.assertEqual([e["changes"] for e in b["environments"]],[[]])

    def test_full_footprint_and_unrealised_requests(self):
        _, edits = realise(self.scene,self.factor,0.8)
        geometry = dict(self.scene.context["enrichment_geometry"],shape="cylinder",xy=[0,0],size=[2,2])
        with self.assertRaisesRegex(PlacementRejected,"footprint"):
            validate_box(dict(edits[0]["value"],xy=[0.7,0.7]),geometry,self.scene.capabilities[self.factor],[])
        a = SceneAdapter(read(EXAMPLES/"maintenance-passage.json"))
        configure(a,dict(self.domain,region_xy_m=[0,0,0.01,0.01]))
        r = dict(factor=self.factor,range=[0.5,1.1],rationale="fixture")
        batch = generate_batch(a.scene,[r],5,3,a.validate,initial=True,experiment={"purpose":"explore"})
        self.assertEqual(len(batch["environments"]),1)
        self.assertEqual(batch["unfilled_slots"],[1,2])
        self.assertTrue(any("authorised region" in reason for reason in batch["rejections"]))
        cooling = SceneAdapter(read(EXAMPLES/"cooling.json"))
        with self.assertRaisesRegex(ValueError,"surface"):
            configure(cooling,self.domain)
        self.assertNotIn("add_obstacle", [c["op"] for c in cooling.scene.capabilities.values()])

    def test_prior_success_and_mixed_evidence_select_an_insertion(self):
        other = SceneAdapter(read(EXAMPLES/"maintenance-passage.json"))
        # A pre-enrichment batch from the same baseline, with measured beacon/cabinet separation.
        scene = self.scene
        scene.capabilities["move"] = dict(op="translate", entity="beacon", axis=0, range=[-0.4,0.4])
        recipe = dict(factor="move",range=[-0.4,0.4],op="translate",entity="beacon",rationale="Inspect separation")
        b = generate_batch(scene,[recipe],1,8,other.validate,initial=True)
        scope = dict(scene_key=scene.key,task=scene.task,policy_version="hypothetical-v1",controller_mode=None)
        b.update(scope)
        for mixed in (False,True):
            feedback = normalise_feedback([dict(environment_id=e["environment_id"],status="completed",
                success=not mixed or (e["parameter"] or 0)>=0,policy_version=scope["policy_version"],source="hypothetical")
                for e in b["environments"]])
            ledger,_ = update_ledger(b,feedback,scope)
            plan = recommend(scene,ledger,3)
            if not mixed:
                self.assertTrue(all(scene.capabilities[k]["op"] == "add_obstacle" for k in plan["eligible_factors"]))
            enrichment_scope(scene,plan,ledger)
            recipe, = allocate(scene,plan,[],ledger)
            self.assertEqual(recipe["op"], "add_obstacle")
            self.assertEqual(recipe["region"], "task_relative_proxy")
            self.assertEqual(recipe["placement_evidence"]["basis"],"scoped_outcome_hypothesis" if mixed else "scene_and_task_with_prior_success")
            self.assertEqual(bool(recipe["placement_evidence"]["related_hypotheses"]),mixed)


@unittest.skipUnless(os.environ.get("FINAL_CAPTURE_USD"), "owner capture unavailable")
class CaptureInsertionTest(unittest.TestCase):
    def test_registered_capture_and_actual_controller_discovery(self):
        from pxr import Usd
        capture = Path(os.environ["FINAL_CAPTURE_USD"])
        original_hash = hashlib.sha256(capture.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for ref in (PIN,"origin/pipeline/simple-desk-eval"):
                team = root/ref.split("/")[-1]
                names = subprocess.check_output(["git","ls-tree","-r","--name-only",ref,"pipeline","sim/clear_desk.py"],text=True)
                for name in names.splitlines():
                    if name.endswith(".py"):
                        path = team/name
                        path.parent.mkdir(parents=True,exist_ok=True)
                        path.write_bytes(subprocess.check_output(["git","show",f"{ref}:{name}"]))
                out = team/"pilot"
                subprocess.run([sys.executable,"-B","-m","adaptive",str(capture),str(out),"--team-spec",str(team/"pipeline/spec.py"),
                    "--sidecar",str(EXAMPLES/"final-capture.ingest.json"),"--robot","compact_franka","--task","Transfer",
                    "--enrichment-domain",str(EXAMPLES/"final-capture.enrichment.json"),"--enrichment-only","--offline","--count","3",
                    "--seed","18","--policy-version",PIN],check=True,stdout=subprocess.DEVNULL)
                manifest = read(out/"batch.json")
                self.assertEqual(len(manifest["environments"]),3)
                control = manifest["environments"][0]["environment_id"]
                nominal = Usd.Stage.Open(str(out/(control+".usda")))
                nominal_spec = read(out/(control+".json"))
                selected = [sys.executable, "-B", "-m", "adaptive.examples.antioch_pilot", str(out/"batch.json"),
                            "--pipeline-root", str(team), "--environment-id"]
                row_id = manifest["environments"][1]["environment_id"]
                checked = subprocess.run([*selected, row_id], check=True, capture_output=True, text=True)
                self.assertIn("Verified 1 standalone USD", checked.stdout)
                missing = subprocess.run([*selected, "unknown-id"], capture_output=True, text=True)
                self.assertNotEqual(missing.returncode, 0)
                self.assertIn("exactly one manifest row", missing.stderr)
                sdk = MagicMock()
                sdk.scenario.side_effect = lambda **kw: lambda fn: fn
                with patch.dict(sys.modules,antioch=sdk):
                    controller = runpy.run_path(str(team/"sim/clear_desk.py"))
                read_spec = runpy.run_path(str(team/"pipeline/spec.py"))["load_spec"]
                for r in manifest["environments"][1:]:
                    key = r["environment_id"]
                    usd = out/(key+".usda")
                    spec = read_spec(out/(key+".json"))
                    check_stage(usd,spec,r["changes"])
                    stage = Usd.Stage.Open(str(usd))
                    task = controller["discover"](stage,"/Scene")
                    edit, = r["changes"]
                    name = edit["entity"]
                    label = f"{name}@{name}"
                    box, = (box for box in task["clutter"] if box["name"] == label)
                    for actual,expected in zip([box["min"],box["max"]],bounds_for(edit["value"])):
                        self.assertLess(math.dist(actual,expected),1e-6)
                    self.assertTrue(controller["inside_box"]([sum(v)/2 for v in zip(box["min"],box["max"])],box,0,0))
                    self.assertEqual(len(task["targets"]),len(nominal_spec["cans"]))
                    # Remove exactly the newly authored scope in memory and restore the environment name.
                    stage.RemovePrim("/Scene/Clutter")
                    stage.GetDefaultPrim().SetCustomDataByKey("task:spec_name",control)
                    self.assertEqual(stage.GetRootLayer().ExportToString(),nominal.GetRootLayer().ExportToString())
                    raw = read(out/(key+".json"))
                    raw["name"] = control
                    raw["clutter"].pop()
                    self.assertEqual(raw,nominal_spec)
                    metrics = dict(scene_asset=r["scene_asset"],scene_version=r["scene_version"],xy_jitter_m=0,
                        cans=[dict(can=0,start_m=[*spec.cans[0].position,spec.desk.height+spec.cans[0].height/2])],
                        cans_total=1,cans_cleared=1,clutter=[label])
                    self.assertTrue(runtime_layout(metrics,r["scene_asset"],r["scene_version"],spec,[name])["verified"])
                    probe = dict(environment_id=key,source="Antioch fixed-policy run",policy_version=PIN,
                                 runs=[dict(outcome="passed",results=dict(metrics,clutter=[]))])
                    self.assertEqual(join_team_results(manifest,normalise_feedback(probe))[0]["status"],"unmatched_layout")
        self.assertEqual(hashlib.sha256(capture.read_bytes()).hexdigest(),original_hash)

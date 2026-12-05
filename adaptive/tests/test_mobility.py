"""Local capture integration. All success/failure assignments here are hypothetical."""
from collections import Counter
from copy import deepcopy
import hashlib
import importlib.util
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
from unittest.mock import MagicMock, patch
import zipfile

from adaptive.adapters.enrichment import configure as configure_enrichment
from adaptive.adapters.feedback import join_team_results, normalise_feedback
from adaptive.adapters.scene import SceneAdapter, export_batch, ingest_adapter, team_usda_writer
from adaptive.core import generate_batch, realise
from adaptive.designer import propose_variations
from adaptive.evidence import empty_ledger, update_ledger
from adaptive.examples.antioch_pilot import check_stage
from adaptive.planner import add_direction, allocate, describe_probe, enrichment_scope, recommend

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
PIN = "23e5790b3c52091ec9da6defdf7dfbb07686ab05"
TASK = "Move the designated target to the goal without prohibited contact."


def suggestion(scene, factor):
    return dict(factor=factor, range=scene.capabilities[factor]["range"], rationale="Fixture proposal")


def score(batch, rule):
    rows = [dict(environment_id=e["environment_id"], policy_version=PIN, status="completed",
                 source="hypothetical mobility acceptance", success=rule(e)) for e in batch["environments"]]
    scope = dict(scene_key=batch["scene_key"], task=TASK, policy_version=PIN, controller_mode=None)
    return update_ledger(batch, join_team_results(batch, normalise_feedback(rows)), scope)


class SemanticEndpointTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("pxr"), "requires usd-core")
    def test_incoming_dependency_blocks_partial_movement(self):
        from pxr import Sdf, Usd, UsdGeom
        from adaptive.adapters.mobility import bound_unit

        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, "/Rig")
        frame = UsdGeom.Xform.Define(stage, "/Rig/Frame")
        other = UsdGeom.Xform.Define(stage, "/Rig/Gauge")
        channel = frame.GetPrim().CreateAttribute("reading", Sdf.ValueTypeNames.Float)
        other.GetPrim().CreateAttribute("input", Sdf.ValueTypeNames.Float).AddConnection(channel.GetPath())
        with self.assertRaisesRegex(ValueError, "crosses movable unit"):
            bound_unit(stage, stage, "/Rig/Frame", root.GetPath(), root.GetPath(), [], None)

    def test_two_independent_actuators_three_relative_recipes(self):
        fixture = dict(task="Calibrate beam spacing", entities={
            "bed": dict(role="support", xy=[0, 0], size=[5, 2]),
            "emitter": dict(xy=[-1, 0], size=[0.1, 0.1], support="bed"),
            "receiver": dict(xy=[1, 0], size=[0.1, 0.1], support="bed")},
            capabilities={k: dict(entity=k, op="translate", axis=0, range=[-0.1, 0.1])
                          for k in ("emitter", "receiver")})
        adapter = SceneAdapter(fixture)
        basis = []
        base = "separation/emitter/receiver"
        self.assertEqual(sum(add_direction(basis, c) for c in adapter.scene.capabilities.values()), 2)
        self.assertEqual(len(adapter.scene.capabilities), 5)
        for moving in ("emitter", "receiver"):
            after, edits = realise(adapter.scene, base+"/move/"+moving, 0.05)
            adapter.validate(edits)
            self.assertEqual([edit["entity"] for edit in edits], [moving])
            self.assertAlmostEqual(math.dist(after["emitter"]["xy"], after["receiver"]["xy"]), 2.05)


@unittest.skipUnless(os.getenv("FINAL_CAPTURE_USD") and importlib.util.find_spec("pxr"), "requires final owner capture and usd-core")
class RegisteredMobilityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        archive = subprocess.check_output(["git", "archive", "--format=zip", PIN, "pipeline", "sim/clear_desk.py"])
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            z.extractall(cls.root)
        cls.spec = cls.root / "pipeline/spec.py"
        def unload():
            for key in list(sys.modules):
                if key == "pipeline" or key.startswith("pipeline."):
                    del sys.modules[key]
        unload()
        cls.addClassCleanup(unload)
        cls.capture = Path(os.environ["FINAL_CAPTURE_USD"])
        cls.source_hash = hashlib.sha256(cls.capture.read_bytes()).hexdigest()
        cls.base_side = EXAMPLES / "final-capture.ingest.json"
        cls.domain = json.loads(cls.base_side.read_bytes())
        cls.grants = {"/Workspace/Assembly_4": dict(x=[-0.05, 0.05], y=[-0.05, 0.05]),
                      "/Workspace/Object_2_Wireless_Mouse1": dict(x=[-0.05, 0.05], y=[-0.05, 0.05])}
        cls.adapter = cls.ingest(cls.grants)
        cls.scene = cls.adapter.scene
        cls.group = next(k for k, u in cls.adapter.mobility.items() if len(u["members"]) == 2)
        cls.target = next(k for k,e in cls.scene.entities.items() if e["role"] == "target")
        cls.pair = "separation/" + "/".join(sorted([cls.group, cls.target]))
        cls.empty = empty_ledger(cls.scene.key, TASK, PIN)

    @classmethod
    def ingest(cls, grants):
        side = deepcopy(cls.domain)
        side["adaptive"]["movable_clutter"] = grants
        config = cls.root / "test-grants.json"
        config.write_text(json.dumps(side))
        return ingest_adapter(cls.capture, config, cls.spec, TASK, "compact_franka")

    def test_authorisation_attachment_closure_and_geometric_bounds(self):
        original = ingest_adapter(self.capture, self.base_side, self.spec, TASK, "compact_franka")
        self.assertNotEqual(original.scene.key, self.scene.key)
        configure_enrichment(original, json.loads((EXAMPLES/"final-capture.enrichment.json").read_bytes()), self.spec)
        self.assertEqual(Counter(c["op"] for c in original.scene.capabilities.values()),
                         {"translate": 2, "separation": 6, "add_obstacle": 8})
        self.assertEqual(self.scene.entities[self.group]["role"], "clutter")
        basis = []
        self.assertEqual(sum(add_direction(basis, c) for c in self.scene.capabilities.values()), 6)
        self.assertFalse(any(c["op"] == "rotate" for c in self.scene.capabilities.values()))
        cap = self.scene.capabilities[self.group+".x"]
        self.assertTrue(-0.05 < cap["range"][0] < 0 < cap["range"][1] < 0.05)
        for value in cap["range"]:
            self.adapter.validate(realise(self.scene, self.group+".x", value)[1])
        with self.assertRaises(ValueError):
            self.adapter.validate(realise(self.scene, self.group+".x", 0.05)[1])
        with self.assertRaisesRegex(ValueError, "complete direct child"):
            self.ingest({"/Workspace/Assembly_4/Object_5_Laptop1_screen": {"x": [-0.01, 0.01]}})
        with self.assertRaisesRegex(ValueError, "non-clutter|protected"):
            self.ingest({"/Workspace/Assembly_0": {"x": [-0.01, 0.01]}})
        # Capture precisely the payload sent to the structured API transport, without a network call.
        def request(payload):
            self.assertEqual(payload["capabilities"][self.pair+"/move/"+self.group]["gains"].keys(), {self.group})
            self.assertIn("layout_geometry_checks", payload["context"])
            self.assertIn("edge/"+self.target, payload["baseline_features"])
            moving = suggestion(self.scene, self.pair+"/move/"+self.group)
            return [dict(moving, range=[1, 2]), dict(moving, hypothesis_feature="distance/goal/"+self.target),
                    dict(moving, hypothesis_feature="distance/"+"/".join(sorted((self.group, self.target))))], {}
        with patch.dict(os.environ, OPENAI_API_KEY="fixture-only"):
            recipes, design = propose_variations(self.scene, request=request, require_openai=True,
                                                  experiment=recommend(self.scene, self.empty, 8))
        self.assertEqual([r["rank"] for r in design["rejected_proposals"]], [1, 2])
        self.assertEqual(recipes[0]["proposal_rank"], 3)

    def test_loose_collider_and_symmetric_pair_follow_distinct_edits(self):
        from pxr import Usd, UsdGeom
        from adaptive.adapters.scene import capture_stage

        unit_key = next(k for k, u in self.adapter.mobility.items() if len(u["members"]) == 1)
        unit = self.adapter.mobility[unit_key]
        original = Usd.Stage.Open(self.adapter.capture_layer)
        for key, movers in [(unit_key+".y", {unit_key}), (self.pair, {self.target, self.group})]:
            d = self.scene.capabilities[key]["range"][1]/2
            entities, edits = realise(self.scene, key, d)
            self.adapter.validate(edits)
            self.assertEqual({e["entity"] for e in edits}, movers)
            raw = self.adapter.project(edits)
            stage = capture_stage(self.adapter, self.adapter.reader(raw))
            before = UsdGeom.XformCache().GetLocalToWorldTransform(original.GetPrimAtPath(unit["root"]))
            after = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(unit["root"]))
            self.assertEqual(before.ExtractRotationMatrix(), after.ExtractRotationMatrix())
            shift = after.ExtractTranslation() - before.ExtractTranslation()
            self.assertAlmostEqual(shift[1], d if unit_key in movers else 0)
            self.assertAlmostEqual(shift[0], 0)
            if key == self.pair:
                for axis in range(2):
                    initial = sum(self.scene.entities[k]["xy"][axis] for k in movers)
                    self.assertAlmostEqual(sum(entities[k]["xy"][axis] for k in movers), initial)

    def test_confounded_feedback_moves_other_endpoint_and_enters_next_ledger(self):
        from pxr import Usd, UsdGeom, UsdPhysics
        first = self.pair + "/move/" + self.target
        plan = recommend(self.scene, self.empty, 8, 1)
        recipes = allocate(self.scene, plan, [suggestion(self.scene, first)], self.empty, validate=self.adapter.validate)
        initial = generate_batch(self.scene, recipes, 18, 8, self.adapter.validate, initial=True, experiment=plan)
        initial.update(experiment=plan)
        self.assertEqual(len(initial["environments"]), 8)
        gap = "footprint_gap/" + "/".join(sorted([self.group, self.target]))
        values = sorted(r["features"][gap] for r in initial["environments"] if r["factor"])
        ledger, findings = score(initial, lambda r: r["factor"] is None or r["features"][gap] >= values[3])
        finding = findings[first]
        self.assertEqual((finding["status"], finding["successes"], finding["failures"]), ("confounded", 4, 3))
        fixed = ["distance/goal/"+self.target, "distance/mount/"+self.target, "edge/"+self.target]
        self.assertTrue(set([gap, *fixed]).issubset(finding["competing_features"]))
        mixed = recommend(self.scene, ledger, 8, 1)
        successful, _ = score(initial, lambda _: True)
        self.assertEqual(recommend(self.scene, successful, 8)["purpose"], "explore")
        self.assertEqual(mixed["purpose"], "discriminate")
        # Even an unrelated primitive proposed first must yield to the available controlled endpoint contrast.
        recipes = allocate(self.scene, mixed, [suggestion(self.scene, self.target+".y")], ledger, validate=self.adapter.validate)
        second = self.pair + "/move/" + self.group
        self.assertEqual([r["factor"] for r in recipes], [second])
        self.assertEqual(mixed["endpoint_contrasts"][second]["fixed"], [self.target])
        follow = generate_batch(self.scene, recipes, 19, 8, self.adapter.validate, experiment=mixed, seen=ledger["conditions"])
        describe_probe(mixed, follow["environments"])
        follow.update(hypothesis_ledger=ledger, experiment=mixed, task=TASK, policy_version=PIN)
        spans = mixed["requested_contrast"]["realised_feature_ranges"]
        for f in fixed:
            self.assertEqual(spans[f][0], spans[f][1])
        self.assertGreater(spans[gap][1]-spans[gap][0], 0.005)
        self.assertEqual(len(follow["environments"]), 8)
        self.assertTrue(all(e["entity"] == self.group for r in follow["environments"] for e in r["changes"]))
        next_ledger, _ = score(follow, lambda _: True)
        self.assertEqual(next_ledger["hypotheses"][second]["status"], "no_observed_weakness")
        self.assertEqual(next_ledger["hypotheses"][first]["status"], "confounded")
        self.assertEqual(next_ledger["sources"], ["hypothetical mobility acceptance"])
        with tempfile.TemporaryDirectory(dir=self.root) as tmp:
            out = Path(tmp)/"next"
            export_batch(self.adapter, follow, out, team_usda_writer(self.spec, self.adapter))
            manifest = json.loads((out/"batch.json").read_bytes())
            sdk = MagicMock()
            sdk.scenario.side_effect = lambda *args, **kwargs: lambda f: f
            with patch.dict(sys.modules, antioch=sdk):
                controller = runpy.run_path(str(self.root/"sim/clear_desk.py"))
            nominal = Usd.Stage.Open(self.adapter.capture_layer)
            for row in manifest["environments"]:
                key = row["environment_id"]
                usd = out/(key+".usda")
                spec = self.adapter.reader(json.loads((out/(key+".json")).read_bytes()))
                relocated = row.get("relocated_clutter", [])
                check_stage(usd, spec, row["changes"], relocated)
                stage = Usd.Stage.Open(str(usd))
                observed = controller["discover"](stage, "/Scene")["clutter"]
                if not row["factor"]:
                    continue
                self.assertEqual(len(relocated), 2)
                for box in relocated:
                    prim = stage.GetPrimAtPath(box["prim"])
                    before = nominal.GetPrimAtPath(box["prim"])
                    self.assertTrue(prim.HasAPI(UsdPhysics.CollisionAPI))
                    self.assertEqual(UsdGeom.Xformable(prim).GetLocalTransformation(), UsdGeom.Xformable(before).GetLocalTransformation())
                    self.assertEqual(prim.GetRelationship("capture:attachedTo").GetTargets(),
                                     before.GetRelationship("capture:attachedTo").GetTargets())
                def record(boxes):
                    records = normalise_feedback(dict(environment_id=key, policy_version=PIN, task=TASK, source="Antioch fixed-policy run",
                        status="completed", success=True, scene_asset=row["scene_asset"], scene_version=row["scene_version"],
                        metrics=dict(observed_clutter_bounds=boxes)))
                    return join_team_results(manifest, records)[0]
                self.assertEqual(record(observed)["success"], True)
                self.assertEqual(record(controller["discover"](nominal, "/Scene")["clutter"])["status"], "unmatched_layout")
                self.assertIsNone(record([])["success"])
        self.assertEqual(hashlib.sha256(self.capture.read_bytes()).hexdigest(), self.source_hash)

    def test_ranked_replay_falls_back_after_geometric_rejection(self):
        # The ordered factor/range pairs are from p2-live-02, enrichment-only; no new model request.
        adapter = ingest_adapter(self.capture, self.base_side, self.spec, TASK, "compact_franka")
        configure_enrichment(adapter, json.loads((EXAMPLES/"final-capture.enrichment.json").read_bytes()), self.spec)
        scene = adapter.scene
        ledger = empty_ledger(scene.key, TASK, PIN)
        plan = recommend(scene, ledger, 3, 1)
        enrichment_scope(scene, plan, ledger)
        ranked = [("add_obstacle/upright_block/clutter-1/1", [0.065,0.080]),
                  ("add_obstacle/upright_block/clutter-2/1", [0.065,0.09]),
                  ("add_obstacle/low_block/target-0/1", [0.09,0.13])]
        proposals = [dict(factor=k, range=bounds, rationale="Saved live proposal") for k,bounds in ranked]
        recipes = allocate(scene, plan, proposals, ledger, validate=adapter.validate)
        self.assertEqual(plan["geometry_checks"][0]["sampled_intervals"], [])
        selected = plan["geometry_checks"][-1]
        self.assertIn(selected["proposal_rank"], (2,3))
        self.assertEqual(recipes[0]["factor"], ranked[selected["proposal_rank"]-1][0])
        batch = generate_batch(scene, recipes, 18, 3, adapter.validate, initial=True, experiment=plan)
        self.assertEqual(len(batch["environments"]), 3)
        self.assertFalse(batch["unfilled_slots"])
        plan = recommend(scene, ledger, 3, 1)
        plan["eligible_factors"] = [ranked[0][0]]
        self.assertFalse(allocate(scene, plan, proposals, ledger, validate=adapter.validate))
        self.assertTrue(plan["nominal_only"])

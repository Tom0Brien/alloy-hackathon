"""Local integration checks. Supply FINAL_CAPTURE_USD for the original owner capture."""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from adaptive.adapters.feedback import normalise_feedback
from adaptive.examples.antioch_pilot import runtime_layout


class FinalCaptureTest(unittest.TestCase):
    def test_simulator_state_binding(self):
        spec = SimpleNamespace(desk=SimpleNamespace(height=0.68),
                               cans=[SimpleNamespace(position=[0.19, 0.06], height=0.13)])
        metrics = dict(scene_asset="a", scene_version="v", xy_jitter_m=0,
                       cans=[dict(can=0, start_m=[0.19, 0.06, 0.745])], cans_total=1, cans_cleared=0)
        self.assertTrue(runtime_layout(metrics, "a", "v", spec)["verified"])
        metrics["cans"][0]["start_m"][0] += 0.01
        check = runtime_layout(metrics, "a", "v", spec)
        self.assertFalse(check["verified"])
        result, = normalise_feedback(dict(runs=[dict(outcome="failed", results=metrics, layout_check=check)]))
        self.assertEqual((result["status"], result["success"]), ("unmatched_layout", None))

    @unittest.skipUnless(os.getenv("FINAL_CAPTURE_USD") and importlib.util.find_spec("pxr"), "requires owner capture")
    def test_calibrated_capture(self):
        from pxr import Usd, UsdPhysics
        from adaptive.adapters.scene import ingest_adapter, team_usda_writer
        from adaptive.core import realise
        from adaptive.examples.antioch_pilot import check_stage

        capture = Path(os.environ["FINAL_CAPTURE_USD"])
        side = Path(__file__).parents[1] / "examples/final-capture.ingest.json"
        original = json.loads(side.read_text())
        stage_hash = hashlib.sha256(capture.read_bytes()).hexdigest()
        self.assertEqual(stage_hash, original["adaptive"]["source_sha256"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec_file = root/"pipeline/spec.py"
            names = subprocess.check_output(["git", "ls-tree", "-r", "--name-only",
                                              "origin/pipeline/simple-desk-eval", "pipeline"], text=True).splitlines()
            for name in names:
                if name.endswith(".py"):
                    path = root/name
                    path.parent.mkdir(exist_ok=True)
                    path.write_bytes(subprocess.check_output(["git", "show", "origin/pipeline/simple-desk-eval:"+name]))
            # Bind the mobile option for compatibility testing only.
            adapter = ingest_adapter(capture, side, spec_file, "transfer", "compact_franka")
            self.assertTrue(adapter.round_support)
            self.assertEqual(adapter.scene.entities["support"]["shape"], "cylinder")
            self.assertEqual(adapter.raw["cans"][0], dict(position=[0.19, 0.06], height=0.13, radius=0.0265, mass=0.015))
            self.assertEqual(adapter.capture_report["frame"]["floor_z_capture_m"], -0.68)
            with self.assertRaises(ValueError):
                adapter.validate([dict(entity="target-0", field="xy", value=[0.23, 0.23])])
            writer = team_usda_writer(spec_file, adapter)
            for i, value in enumerate((0, 0.02, -0.015)):
                _, changes = realise(adapter.scene, "target-0.x", value) if value else (None, [])
                adapter.validate(changes)
                raw = adapter.project(changes)
                path = root/f"qa-{i}.usda"
                writer(raw, path)
                check_stage(path, adapter.reader(raw))
                stage = Usd.Stage.Open(str(path))
                self.assertFalse(stage.GetPrimAtPath("/Scene/DeskLegs"))
                self.assertTrue(stage.GetPrimAtPath("/Scene/Capture/Assembly_0/Desktop").HasAPI(UsdPhysics.CollisionAPI))
                self.assertEqual(stage.GetPrimAtPath("/Scene/Capture/Assembly_4/Object_5_Laptop1_screen")
                                 .GetRelationship("capture:attachedTo").GetTargets()[0].pathString,
                                 "/Scene/Capture/Assembly_4/Object_4_Laptop1_base")
            self.assertEqual(adapter.scene.key, ingest_adapter(capture, side, spec_file, "transfer", "compact_franka").scene.key)
            # The original authoring stays intact even with a different explicitly configured mass.
            next(iter(original["adaptive"]["target_overrides"].values()))["mass_kg"] = 0.27
            full = root/"full.json"
            full.write_text(json.dumps(original))
            heavy = ingest_adapter(capture, full, spec_file, "transfer", "compact_franka")
            self.assertNotEqual(adapter.scene.key, heavy.scene.key)
            self.assertEqual(heavy.raw["cans"][0]["mass"], 0.27)
            heavy_stage = Usd.Stage.Open(heavy.capture_layer)
            self.assertAlmostEqual(heavy_stage.GetPrimAtPath(heavy.target_paths[0]).GetAttribute("physics:mass").Get(), 0.27)
            # Release the temporary team modules so other test cases can load their own checkout.
            for name in list(sys.modules):
                if name == "pipeline" or name.startswith("pipeline."):
                    sys.modules.pop(name)
        self.assertEqual(stage_hash, hashlib.sha256(capture.read_bytes()).hexdigest())

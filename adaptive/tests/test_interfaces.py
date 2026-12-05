"""Read-only integration tests against fetched team branches. No simulator or network calls."""

import importlib.util
import json
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from adaptive.adapters.feedback import join_team_results, normalise_feedback
from adaptive.adapters.scene import team_reader


PIPELINE = "origin/pipeline/simple-desk-eval"
CAPTURE = "origin/feature/scene-variations"
USD = importlib.util.find_spec("pxr") is not None


def files(ref, directory):
    return subprocess.check_output(["git", "ls-tree", "-r", "--name-only", ref, directory], text=True).splitlines()


def extract(ref, name, folder):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(subprocess.check_output(["git", "show", f"{ref}:{name}"]))
    return path


def generate(*args):
    return subprocess.run([sys.executable, "-B", "-m", "adaptive", *map(str,args)], capture_output=True,
                          text=True, check=True)


class InterfaceTest(unittest.TestCase):
    @unittest.skipUnless(USD, "optional OpenUSD bindings required")
    def test_reconstructed_capture_to_followup(self):
        from pxr import Sdf, Usd
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in files(PIPELINE, "pipeline") + files(PIPELINE, "captures/workspace_proto"):
                extract(PIPELINE, name, root)
            capture = extract(CAPTURE, "examples/workspace.usda", root)
            side = root/"captures/workspace_proto/workspace.ingest.json"
            original = capture.read_bytes(), side.read_bytes()
            options = ["--team-spec", root/"pipeline/spec.py", "--offline", "--count", 8,
                       "--sidecar", side, "--max-factors", 1, "--policy-version", "integration-fixture"]
            generate(capture, root/"one", *options)
            batch = json.loads((root/"one/batch.json").read_text())
            self.assertEqual(len({r["scene_asset"] for r in batch["environments"]}), 8)
            self.assertEqual(batch["capture"]["inputs"]["scene"]["sha256"], hashlib.sha256(original[0]).hexdigest())
            control, = (row for row in batch["environments"] if not row["changes"])
            control_path = root/"one"/(control["environment_id"]+".usda")
            reference = Usd.Stage.Open(str(control_path))
            source = Usd.Stage.Open(str(capture))
            for p in source.Traverse():
                if p == source.GetDefaultPrim():
                    continue
                preserved = reference.GetPrimAtPath("/Scene/Capture/"+p.GetName())
                self.assertEqual(preserved.GetAppliedSchemas(), p.GetAppliedSchemas())
                for attr in p.GetAuthoredAttributes():
                    self.assertEqual(preserved.GetAttribute(attr.GetName()).Get(), attr.Get())
            summaries = []
            for row in batch["environments"]:
                stage = Usd.Stage.Open(str(root/"one"/(row["environment_id"]+".usda")))
                self.assertTrue(stage.GetPrimAtPath("/Scene/Capture/LaptopScreen"))
                self.assertEqual(len([p for p in stage.Traverse() if p.GetCustomDataByKey("task:role") == "target"]), 3)
                # Restore only the intended edits in memory. All other authored USD must match byte-for-byte.
                copy = Sdf.Layer.CreateAnonymous(".usda")
                copy.TransferContent(stage.GetRootLayer())
                restored = Usd.Stage.Open(copy)
                restored.GetDefaultPrim().SetCustomDataByKey("task:spec_name", control["environment_id"])
                for edit in row["changes"]:
                    self.assertEqual(edit["field"], "xy")
                    idx = int(edit["entity"].split("-")[-1])
                    path = f"/Scene/Cans/Can_{idx}"
                    restored.GetPrimAtPath(path).GetAttribute("xformOp:translate").Set(
                        reference.GetPrimAtPath(path).GetAttribute("xformOp:translate").Get())
                self.assertEqual(copy.ExportToString(), reference.GetRootLayer().ExportToString())
                summaries.append(dict(scene_asset=row["scene_asset"], scene_version=row["scene_version"],
                                      source="integration fixture", policy_version="integration-fixture",
                                      runs=[dict(outcome="failed", results=dict(cans_total=3,cans_cleared=3,
                                                clutter_contacts={"screen":1}, xy_jitter_m=0.0))]))
            fixture = root/"synthetic-summaries.json"
            fixture.write_text(json.dumps(summaries))
            generate(capture, root/"two", *options, "--previous", root/"one/batch.json", "--feedback", fixture)
            second = json.loads((root/"two/batch.json").read_text())
            self.assertEqual(second["feedback"]["matched"], 8)
            self.assertTrue(second["findings"])
            self.assertNotEqual(second["recipes"], batch["recipes"])
            self.assertEqual(original, (capture.read_bytes(), side.read_bytes()))

    @unittest.skipUnless(USD and (os.environ.get("NODE_BINARY") or shutil.which("node")),
                         "detector JSON bridge requires OpenUSD and Node")
    def test_current_browser_exporter_to_antioch(self):
        from pxr import Usd
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in files(PIPELINE, "pipeline"):
                extract(PIPELINE, name, root)
            exporter = extract(CAPTURE, "capture/objects.js", root)
            part = dict(name="probe", shape="cylinder", width=5, depth=5, height=12,
                        x=35, y=70, z=6, yaw=0, tilt=0)
            base = dict(part, name="frame", shape="box", x=20, y=30, width=18, depth=12, height=2, z=1)
            lid = dict(base, name="lid", height=9, depth=1, hinge=[20,25,2], tilt=12)
            data = dict(desk_width_cm=80, desk_depth_cm=120, objects=[part,base,lid],
                        attachments=[dict(child="lid",parent="frame",kind="hinged")],
                        accepted=False, review=["fixture review"], revisions=2, preview="unused")
            capture = root/"detector.json"
            capture.write_text(json.dumps(data))
            capture.with_suffix(".ingest.json").write_text(json.dumps(dict(desk_height=0.74,
                roles={"/Workspace/Object_1_probe":"target"})))
            generate(capture, root/"batch", "--team-spec", root/"pipeline/spec.py", "--capture-exporter", exporter,
                     "--node", os.environ.get("NODE_BINARY", "node"), "--offline", "--count", 4, "--max-factors", 1)
            batch = json.loads((root/"batch/batch.json").read_text())
            self.assertEqual(batch["capture"]["cans"][0]["from"], "/Workspace/Object_1_probe")
            self.assertEqual(batch["capture"]["cans"][0]["position"], [-0.05,0.1])
            self.assertEqual(batch["capture"]["detector_review"], dict(accepted=False, review=["fixture review"], revisions=2))
            for row in batch["environments"]:
                stage = Usd.Stage.Open(str(root/"batch"/(row["environment_id"]+".usda")))
                prim = stage.GetPrimAtPath("/Scene/Capture/Assembly_2/Object_3_lid")
                self.assertEqual(prim.GetAttribute("capture:joint").Get(), "hinged")
                dest, = prim.GetRelationship("capture:attachedTo").GetTargets()
                self.assertTrue(stage.GetPrimAtPath(dest))
                self.assertEqual(prim.GetAttribute("xformOp:rotateX").Get(), 12)
            subprocess.run([sys.executable, "-m", "adaptive.examples.antioch_pilot", root/"batch/batch.json",
                            "--pipeline-root", root], check=True, capture_output=True)

    def test_round_desktop_keeps_pedestal_fixed(self):
        from adaptive.adapters.capture import DetectionAdapter

        part = dict(name="block", shape="box", width=10, depth=10, height=10,
                    x=50, y=75, z=5, yaw=0, tilt=0)
        pedestal = dict(part, name="pedestal", x=50, y=50, height=60, z=-33)
        adapter = DetectionAdapter(dict(desk_width_cm=100, desk_depth_cm=100, desktop_shape="cylinder",
                                        objects=[part, pedestal]))
        move = dict(entity="assembly", field="xy", value=[0.6, 0.75])
        adapter.validate([move])
        self.assertEqual(adapter.project([move])["objects"][1], pedestal)
        with self.assertRaisesRegex(ValueError, "elliptical desktop"):
            adapter.validate([dict(move, value=[0.94, 0.75])])

    @unittest.skipUnless(USD, "optional OpenUSD bindings required")
    def test_detected_object_json_and_usda(self):
        # Synthetic detector response and the upstream objectScene() export of that response.
        from pxr import Usd
        part = dict(name="probe", shape="cylinder", width=5, depth=5, height=12,
                    x=20, y=35, z=6, yaw=15, tilt=0)
        data = dict(desk_width_cm=80, desk_depth_cm=120, objects=[part], capture_id="fixture")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            json_input = root / "input.json"
            json_input.write_text(json.dumps(data))
            usd_input = Path(__file__).parent / "fixtures/detected-cylinder.usda"
            generate(json_input, root/"json", "--offline", "--count", 8)
            generate(usd_input, root/"usd", "--offline", "--count", 8)
            def rows(folder):
                return json.loads((root/folder/"batch.json").read_text())["environments"]
            for a,b in zip(rows("json"), rows("usd"), strict=True):
                raw = json.loads((root/"json"/(a["environment_id"]+".json")).read_text())
                self.assertEqual(raw["capture_id"], "fixture")
                obj = raw["objects"][0]
                stage = Usd.Stage.Open(str(root/"usd"/(b["environment_id"]+".usda")))
                prim = stage.GetPrimAtPath("/Workspace/Object_1_probe")
                pos = prim.GetAttribute("xformOp:translate").Get()
                for key, v in zip(("x","y","z"), pos, strict=True):
                    self.assertAlmostEqual(obj[key]/100, v)
                self.assertEqual(obj["yaw"], prim.GetAttribute("xformOp:rotateZ").Get())

    def test_all_current_pipeline_examples(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for filename in files(PIPELINE, "pipeline"):
                if filename.endswith(".py"):
                    extract(PIPELINE, filename, root)
            spec = root/"pipeline/spec.py"
            reader = team_reader(spec)
            examples = [p for p in files(PIPELINE, "specs") if p.endswith(".json")]
            self.assertTrue(examples)
            for name in examples:
                with self.subTest(name=name):
                    path = extract(PIPELINE, name, root)
                    out = root / path.stem
                    generate(path,out,"--team-spec",spec,"--count",12,"--offline",*(["--also-usda"] if USD else []))
                    batch = json.loads((out/"batch.json").read_text())
                    for row in batch["environments"]:
                        raw = json.loads((out/(row["environment_id"]+".json")).read_text())
                        self.assertEqual(reader(raw).scenario, reader(json.loads(path.read_text())).scenario)
                        if USD:
                            from pxr import Usd
                            stage = Usd.Stage.Open(str(out/(row["environment_id"]+".usda")))
                            self.assertEqual(stage.GetDefaultPrim().GetName(), "Scene")
                    if USD:
                        row = batch["environments"][1]
                        summary = dict(scene_version=row["scene_version"], scene_asset=row["scene_asset"],
                                       runs=[dict(outcome="passed",results=dict(cans_cleared=3,cans_total=3))])
                        result, = join_team_results(batch, normalise_feedback(summary))
                        self.assertEqual(result["environment_id"], row["environment_id"])

    @unittest.skipUnless(USD, "optional OpenUSD bindings required")
    def test_real_capture_overlay(self):
        from pxr import Usd
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = extract(CAPTURE, "examples/workspace.usda", root)
            out = root/"capture"
            generate(source,out,"--count",12,"--offline","--task","Investigate transfer past the laptop")
            original = Usd.Stage.Open(str(source))
            batch = json.loads((out/"batch.json").read_text())
            for row in batch["environments"]:
                changed = Usd.Stage.Open(str(out/(row["environment_id"]+".usda")))
                deltas = []
                for name in ("Desktop","LaptopBase","LaptopScreen"):
                    path = "/Workspace/" + name
                    a,b = [s.GetPrimAtPath(path).GetAttribute("xformOp:transform").Get() for s in (original,changed)]
                    self.assertEqual(a.ExtractRotationMatrix(), b.ExtractRotationMatrix())
                    delta = b.ExtractTranslation() - a.ExtractTranslation()
                    self.assertAlmostEqual(delta[2],0)
                    if name == "Desktop":
                        self.assertEqual(a,b)
                    else:
                        deltas.append(delta)
                self.assertLess((deltas[0]-deltas[1]).GetLength(),1e-12)
                if row["changes"]:
                    self.assertGreater(deltas[0].GetLength(),0)

    def test_cli_fixture_loop(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = Path(__file__).parents[1]/"examples/inspection.json"
            common = ["--offline","--count",100,"--policy-version","fixture-v1"]
            generate(source,root/"first",*common)
            batch = json.loads((root/"first/batch.json").read_text())
            rows = [dict(environment_id=r["environment_id"],status="completed",success=(r["parameter"] or 0)>0,
                         policy_version="fixture-v1") for r in batch["environments"]]
            feedback = root/"labelled-synthetic-feedback.json"
            feedback.write_text(json.dumps(rows))
            generate(source,root/"second",*common,"--previous",root/"first/batch.json","--feedback",feedback)
            second = json.loads((root/"second/batch.json").read_text())
            self.assertTrue(second["experimental_findings"])
            self.assertTrue(all("feature" in f or "all_failed" in f for f in second["findings"].values()))
            self.assertNotEqual(batch["environments"],second["environments"])
            self.assertEqual(second["previous_condition_report"]["representative_held_out"],{})
            with self.assertRaises(subprocess.CalledProcessError):
                generate(source,root/"bad",*common,"--previous",root/"first/batch.json","--feedback",feedback,
                         "--policy-version","changed")

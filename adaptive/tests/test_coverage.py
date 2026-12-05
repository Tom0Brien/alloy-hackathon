import json
import math
import unittest
from pathlib import Path

from adaptive.adapters.scene import SceneAdapter
from adaptive.core import generate_batch, measure, realise


class CoverageTest(unittest.TestCase):
    def test_cooling_boundaries_and_rejected_endpoint(self):
        path = Path(__file__).parents[1] / "examples/cooling.json"
        a = SceneAdapter(json.loads(path.read_text()))
        recipes = [dict(factor="processor.load", range=[0.7, 1.4], rationale="Thermal sensitivity")]
        batch = generate_batch(a.scene, recipes, 1, 8, a.validate, initial=True)
        values = [r["parameter"] for r in batch["environments"][1:]]
        self.assertEqual((values[0], values[-1]), (0.7, 1.4))
        self.assertTrue(all(0.7+i*0.1-1e-12 <= v <= 0.8+i*0.1+1e-12 for i,v in enumerate(values)))
        self.assertEqual(batch, generate_batch(a.scene, recipes, 1, 8, a.validate, initial=True))
        def validate(edits):
            if edits and edits[0]["value"] >= 18 * 1.4:
                raise ValueError("test constraint")
        constrained = generate_batch(a.scene, recipes, 1, 8, validate, initial=True)
        self.assertEqual(constrained["rejected_endpoints"][0]["value"], 1.4)
        self.assertLess(constrained["environments"][-1]["parameter"], 1.4)
        followup = generate_batch(a.scene, recipes, 1, 8, a.validate, initial=False)
        self.assertEqual(followup["sampling"], "procedural")
        self.assertNotEqual(followup["environments"], batch["environments"])

    def test_pair_motion_uses_only_permitted_axes_and_keeps_midpoint(self):
        path = Path(__file__).parents[1] / "examples/inspection.json"
        raw = json.loads(path.read_text())
        for axis in (0, 1):
            raw["capabilities"][f"marker.{axis}"] = dict(entity="marker", op="translate", axis=axis,
                                                         range=[-0.03, 0.04])
        a = SceneAdapter(raw)
        key = "separation/marker/panel"
        cap = a.scene.capabilities[key]
        for value in cap["range"]:
            after, changes = realise(a.scene, key, value)
            a.validate(changes)
            self.assertEqual(len(changes), 2)
            for axis in (0, 1):
                marker_delta = after["marker"]["xy"][axis] - raw["entities"]["marker"]["xy"][axis]
                panel_delta = after["panel"]["xy"][axis] - raw["entities"]["panel"]["xy"][axis]
                self.assertAlmostEqual(marker_delta, -panel_delta)
                self.assertTrue(-0.030000001 <= marker_delta <= 0.040000001)
            self.assertAlmostEqual(math.dist(after["panel"]["xy"], after["marker"]["xy"]),
                                   cap["baseline_distance_m"] + value)
            self.assertIn("footprint_gap/marker/panel", measure(after))
        del raw["capabilities"]["marker.0"]
        a = SceneAdapter(raw)
        _, edits = realise(a.scene, key, -0.01)
        self.assertEqual([e["entity"] for e in edits], ["panel"])

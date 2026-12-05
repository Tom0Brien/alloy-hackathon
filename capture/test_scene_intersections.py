import unittest
from unittest.mock import patch

from scene_review import scene_intersections, separate_loose_items
from server import detect, laptop_parts


def box(name, x=30, y=30, z=2, **changes):
    return dict(dict(tabletop_item=True, name=name, x=x, y=y, z=z, shape="box", width=4, depth=4,
                     height=4, tilt=0, yaw=0), **changes)


def scene(*parts):
    return dict(desktop_shape="cylinder", desk_width_cm=60, desk_depth_cm=60,
                objects=list(parts), laptops=[], attachments=[])


class SceneIntersections(unittest.TestCase):
    def test_latest_capture(self):
        base = box("base", 30, 19, 1, width=30, depth=22, height=2)
        mouse = box("mouse", 12, 15, 2, width=7, depth=11, yaw=8)
        can = box("can", 47, 16, 6.5, width=7, depth=7, height=13, shape="cylinder")
        post = box("post", z=-33, width=13, depth=13, height=65, shape="cylinder")
        self.assertCountEqual(scene_intersections(scene(base, mouse, can, post)),
                              [("base", "mouse"), ("base", "can"), ("Desktop", "post")])

    def test_separated_shapes_with_overlapping_bounding_boxes(self):
        rod = box("rod", z=3, width=20, depth=1, tilt=15, yaw=45)
        self.assertFalse(scene_intersections(scene(rod, dict(rod, name="parallel", x=26))))
        cylinder = box("cup", shape="cylinder")
        self.assertFalse(scene_intersections(scene(cylinder, dict(cylinder, name="can", x=33, y=33))))

    def test_lid_stacking_and_containment(self):
        for angle in (0, 50, 90, 105, 180):
            base, lid = laptop_parts(dict(name="Laptop", x=30, y=30, yaw=25, width=30,
                depth=22, base_thickness=2, screen_length=20, screen_thickness=1,
                opening_degrees=angle))
            self.assertFalse(scene_intersections(scene(base, lid)))
        large = box("large", z=4, width=10, depth=10, height=8)
        self.assertEqual(scene_intersections(scene(large, box("inside"))), [("large", "inside")])
        self.assertFalse(scene_intersections(scene(large, box("on_top", z=10))))

    def test_only_tabletop_items_survive_initial_and_corrected_drafts(self):
        can = box("can", rests_on_table=True)
        chair = box("chair", tabletop_item=False, rests_on_table=False)
        post = box("post", z=-30, rests_on_table=False)
        corrections = scene(can, post, chair)
        corrections["attachments"] = [dict(child="post", parent="Desktop", kind="fixed")]
        with patch("server.ask_vision", side_effect=[scene(chair, can),
                dict(finding="Adjusted can", corrected_scene=corrections),
                dict(finding="Reviewed", corrected_scene=None)]) as ask:
            result = detect([], "", {})
        self.assertEqual([obj["name"] for obj in result["objects"]], ["can"])
        self.assertEqual(result["attachments"], [])
        for call in (ask.call_args_list[1], ask.call_args_list[2]):
            self.assertNotIn('"name": "chair"', call.args[1][-2]["text"])
            self.assertNotIn('"name": "post"', call.args[1][-2]["text"])

    def test_small_overlap_moves_only_loose_mouse(self):
        mouse = box("mouse", x=15, y=28, width=6, depth=9)
        base = box("pc_base", width=30, depth=22, height=2, z=1)
        layout = scene(base, mouse)
        self.assertIn("mouse", separate_loose_items(layout, {"mouse"}))
        self.assertEqual(base["x"], 30)
        self.assertLess(mouse["x"], 15)
        self.assertFalse(scene_intersections(layout))

    def test_review_requires_correction_before_export(self):
        part = box("a", rests_on_table=False)
        draft = scene(part, dict(part, name="b"))
        fixed = scene(part, dict(part, name="b", x=35))
        with patch("server.ask_vision", side_effect=[
                draft, dict(finding="Moved b", corrected_scene=fixed),
                dict(finding="Matches capture", corrected_scene=None)]) as ask:
            result = detect([], "", {})
        self.assertTrue(result["accepted"])
        self.assertEqual(ask.call_args_list[1].args[2]["properties"]["corrected_scene"]["type"], "object")
        with patch("server.MAX_CORRECTIONS", 0), patch("server.ask_vision", return_value=draft):
            with self.assertRaisesRegex(ValueError, "a and b"):
                detect([], "", {})

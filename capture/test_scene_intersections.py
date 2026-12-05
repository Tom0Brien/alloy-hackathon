import unittest
from unittest.mock import patch

from scene_review import geometry_checks, scene_intersections, separate_loose_items, surfaces
from server import detect, laptop_parts
from overlay_server import check_scene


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

    def test_pen_moves_inside_oval_even_without_a_collision(self):
        pen = box("pen", x=57, y=33, z=0.5, width=13, depth=1, height=1, yaw=35,
                  rests_on_table=True)
        draft = scene(pen)
        draft["desk_depth_cm"] = 40
        with patch("server.ask_vision", side_effect=[draft, dict(finding="OK", corrected_scene=None)]):
            result = detect([], "", {})
        placed, = result["objects"]
        self.assertEqual(placed["yaw"], 35)
        self.assertLess(placed["x"], 57)
        for face in surfaces(placed):
            for x, y, _ in face:
                self.assertLessEqual(((x-30)/30)**2 + ((y-20)/20)**2, 1.001)

    def test_rectangular_edge_and_tilted_cylinder(self):
        pen = box("pen", x=57, width=1, depth=1, height=12, z=0.5,
                  yaw=90, tilt=90, shape="cylinder")
        layout = scene(pen)
        layout["desktop_shape"] = "box"
        self.assertIn("pen extends outside the tabletop boundary", geometry_checks(layout)[1])
        separate_loose_items(layout, {"pen"})
        self.assertAlmostEqual(pen["x"], 54, delta=0.011)
        self.assertEqual(geometry_checks(layout), ([], []))

    def test_cannot_accept_oversize_or_attached_overhang(self):
        impossible = scene(box("pen", width=70, height=1, rests_on_table=True))
        laptop = scene()
        laptop["laptops"] = [dict(name="laptop", x=30, y=49, yaw=0, width=10, depth=15,
                                 base_thickness=2, screen_length=20, screen_thickness=1,
                                 opening_degrees=120)]
        for draft, name in [(impossible, "pen"), (laptop, "laptop_screen")]:
            with self.subTest(name=name), patch("server.MAX_CORRECTIONS", 0), patch("server.ask_vision", return_value=draft):
                with self.assertRaisesRegex(ValueError, name + " extends outside the tabletop boundary"):
                    detect([], "", {})

    def test_editor_allows_overhang_and_blocks_overlapping_objects(self):
        pen = box("pen", x=59, width=12)
        mouse = box("mouse", x=56, y=40)
        layout = scene(pen, mouse)
        report = check_scene(layout)
        self.assertEqual(report["errors"], [])
        self.assertIn("pen extends outside the tabletop boundary", report["warnings"])
        mouse["y"] = pen["y"]
        report = check_scene(layout)
        self.assertIn("pen overlaps mouse", report["errors"])
        self.assertIn("pen extends outside the tabletop boundary", report["warnings"])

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

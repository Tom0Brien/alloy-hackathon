import base64
from copy import deepcopy
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from aruco_board import Registration, board_map, circle_rim, inspect_frame
from overlay_server import reconstruct


def fixture(quad, marker_ids=range(24)):
    """Known desk in cm, with the board offset and rotated on the desk."""
    paper = np.full((300, 460), 255, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for tag in marker_ids:
        x, y = 50 + (tag % 6)*65, 50 + (tag // 6)*65
        paper[y-12:y+13, x-12:x+13] = cv2.aruco.generateImageMarker(dictionary, tag, 25)
    transform = cv2.getPerspectiveTransform(np.float32([[0,0],[459,0],[459,299],[0,299]]), np.float32(quad))
    image = cv2.warpPerspective(paper, transform, (900, 700), borderValue=165)
    uri = "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", image)[1]).decode()
    def point(x, y):
        # Desk center at sheet pixel (215,144); desk +X tilted 15 degrees.
        c, s = np.cos(np.pi/12), np.sin(np.pi/12)
        # All numbered board maps have their origin at the same marker-grid center.
        return dict(u=500+(16.5+c*x-s*y-16.25)*1000/104,
                    v=500-(-9.4+s*x+c*y+9.75)*1000/104)
    return uri, point


VIEWS = [[[215,192],[700,155],[698,480],[204,503]], [[133,232],[706,140],[790,465],[266,582]]]
DRAFT = dict(desk_width_cm=60, desk_depth_cm=40, desktop_shape="box", attachments=[],
             laptops=[dict(name="Laptop", x=18, y=17, yaw=82, width=10, depth=8,
                           base_thickness=1, screen_length=8, screen_thickness=.4, opening_degrees=100)],
             objects=[dict(name="Pen", shape="box", tabletop_item=True, rests_on_table=True,
                           x=2, y=4, z=1, yaw=47, tilt=0, width=8, depth=.8, height=.8)])


class BoardTests(unittest.TestCase):
    def setUp(self):
        masks = patch("overlay_server.measure_footprints", return_value=[])
        masks.start()
        self.addCleanup(masks.stop)

    def test_board_maps_agree_after_camera_reversal(self):
        views = [fixture(VIEWS[0]), fixture(VIEWS[0][2:]+VIEWS[0][:2])]
        for image, _ in views:
            view, pose = board_map(image, inspect_frame(image)[0], 65, {})
            corners, ids, _ = cv2.aruco.ArucoDetector(
                cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)).detectMarkers(view)
            points = {int(tag): quad[0].mean(axis=0) for tag,quad in zip(ids.ravel(),corners)}
            self.assertGreaterEqual(len(points), 12)
            for tag in points:
                xy = pose.inverse @ [*points[tag],1]
                np.testing.assert_allclose(xy[:2], [6.5*(tag%6),-6.5*(tag//6)],atol=.25)

    def test_rim_requires_agreement(self):
        views = []
        for radius in [184,186,240]:
            img = np.zeros((800,800,3),np.uint8)
            cv2.circle(img, (395,370), radius, (220,220,220),-1,cv2.LINE_AA)
            views.append(img)
        reg = Registration(np.diag([.1,-.1,1]), (799,799), 12, 1.,np.array([400,400]))
        desk = dict(frame=1,center=dict(u=500,v=460),right=dict(u=750,v=460),back=dict(u=500,v=220))
        regs = dict.fromkeys(range(1,4),reg)
        fit = circle_rim(views, regs, desk)
        np.testing.assert_allclose(fit,[39.5,-37,18.5],atol=.4)
        self.assertIsNone(circle_rim(views[1:],regs,desk))

    def test_silhouettes_locate_hinge_and_both_sides(self):
        from footprints import _vertical_column, mask_pose
        mapped = Registration(np.array([[.1,0,-40],[0,-.1,40],[0,0,1.]]),
                              (799,799),12,1.,np.array([400,400]))
        masks = {name: [] for name in ("laptop","mouse","bottle")}
        items = dict(laptop=dict(width=30,depth=20,screen_length=18,opening_degrees=96,base_thickness=1),
                     mouse=dict(width=6,depth=9,height=4), bottle=dict(width=8,depth=8,height=20))
        plane = lambda x,y,z: [[-x,-y,z],[x,-y,z],[x,y,z],[-x,y,z]]
        base = plane(15,10,1)
        lid = [[-15,10,1],[15,10,1],[15,12,19],[-15,12,19]]
        for eye in ((0,-75,58),(63,27,52),(-50,48,67),(-55,-45,68)):
            forward = -np.array(eye,dtype=float)
            forward /= np.linalg.norm(forward)
            right = np.cross(forward,[0,0,1])
            right /= np.linalg.norm(right)
            R = np.array([right,np.cross(forward,right),forward])
            P = np.array([[550,0,320],[0,550,320],[0,0,1.]]) @ np.c_[R,-R@eye]
            reg = Registration(np.linalg.inv(P[:,[0,1,3]]),(640,640),12,1.,np.array([320,320]))
            vertical = _vertical_column(reg)
            for name in masks:
                binary = np.zeros((641,641),np.uint8)
                if name == "laptop":
                    polygons = [base,lid]
                else:
                    x = 22 if name == "mouse" else -23
                    obj = items[name]
                    vertices = plane(obj["width"]/2,obj["depth"]/2,0)+plane(obj["width"]/2,obj["depth"]/2,obj["height"])
                    polygons = [np.array(vertices)+[x,0,0]]
                for poly in polygons:
                    projected = np.c_[poly,np.ones(len(poly))] @ P.T
                    pix = np.int32(projected[:,:2]/projected[:,2,None])
                    cv2.fillConvexPoly(binary,cv2.convexHull(pix),1)
                masks[name].append((binary,reg,vertical))
        measured = {name:mask_pose(values,mapped,name,items[name],None) for name,values in masks.items()}
        center = mapped.project(measured["laptop"][0])
        hinge = mapped.project(measured["laptop"][1])
        self.assertGreater(hinge[1]-center[1],7)
        self.assertLess(abs(hinge[0]-center[0]),2)
        self.assertLess(mapped.project(measured["bottle"][0])[0]-center[0],-20)
        mouse = mapped.project(measured["mouse"][0])
        self.assertGreater(mouse[0]-center[0],18)
        width_axis = mapped.project(measured["mouse"][1])-mouse
        self.assertGreater(abs(width_axis[0]),abs(width_axis[1]))

    def test_video_across_calibrated_views(self):
        views = [fixture(quad) for quad in VIEWS]
        (img1, a), (img2, b) = views
        draft = deepcopy(DRAFT)
        draft.update(desk_landmarks=dict(frame=1, center=a(0,0), right=a(25,0), back=a(0,17)),
                     object_landmarks=[dict(name="Pen", frame=2, foot=b(23,7), axis=b(27,7)),
                                       dict(name="Laptop", frame=1, foot=a(-5,-2), axis=a(-5,2))])
        with patch("overlay_server.ask_vision", return_value=draft) as vision:
            result = reconstruct([img1,img2], {}, "test")
        vision.assert_called_once()
        self.assertEqual(result["calibration"]["positioned"], ["Laptop","Pen"])
        self.assertEqual(result["calibration"]["frames"], [1,2])
        self.assertFalse(result["errors"])
        self.assertTrue(result["warnings"])  # Confirm the pen wasn't moved to hide its overhang.
        scene = result["scene"]
        np.testing.assert_allclose([scene["desk_width_cm"],scene["desk_depth_cm"]],[50,34],atol=.3)
        for part, x, y in [(scene["objects"][0],48,24),(scene["objects"][1],20,15)]:
            np.testing.assert_allclose([part["x"],part["y"],part["yaw"]],[x,y,0],atol=.3)
        self.assertEqual(len(scene["attachments"]),1)

    def test_missing_observations_fall_back(self):
        img, point = fixture(VIEWS[0])
        desk = dict(frame=1, center=point(0,0), right=point(25,0), back=point(0,17))
        for marks in [None, desk]:
            draft = dict(deepcopy(DRAFT), desk_landmarks=marks, object_landmarks=[])
            with patch("overlay_server.ask_vision", return_value=draft):
                result = reconstruct([img], {"desk_width_cm":55}, "test")
            self.assertEqual(result["scene"]["desk_width_cm"],55)
            self.assertEqual(result["calibration"]["estimated"],["Laptop","Pen"])
            self.assertEqual(result["calibration"]["positioned"],[])

    def test_degenerate_or_missing_board(self):
        for tags in [[], range(6), range(4)]:
            image, _ = fixture(VIEWS[0], tags)
            pose, count = inspect_frame(image)
            self.assertIsNone(pose)
            self.assertEqual(count,len(tags))
        with patch("overlay_server.ask_vision", return_value=deepcopy(DRAFT)) as vision:
            result = reconstruct([image], {}, "test")
        self.assertEqual(result["calibration"]["frames"],[])
        self.assertNotIn("desk_landmarks",vision.call_args.args[2]["properties"])

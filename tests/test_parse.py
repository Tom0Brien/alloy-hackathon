import cv2
import numpy as np

from realsim.recon.base import Reconstruction
from realsim.scene.parse import object_hull


def _look_at(eye, target):
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], 1)
    T[:3, 3] = eye
    return T


def test_visual_hull_recovers_a_can_from_masks():
    """Eight views of a 12 cm can: the hull from its silhouettes has its height and radius."""
    H, W, f, h = 240, 320, 300.0, 0.74
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    th = np.linspace(0, 2 * np.pi, 64)
    zs = np.linspace(h, h + 0.12, 13)
    can = np.array([[0.03 * np.cos(a), 0.03 * np.sin(a), z] for a in th for z in zs])
    poses, masks = [], []
    for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        eye = np.array([0.6 * np.cos(a), 0.6 * np.sin(a), h + 0.4])
        T = _look_at(eye, np.array([0.0, 0.0, h + 0.06]))
        w2c = np.linalg.inv(T)
        pc = can @ w2c[:3, :3].T + w2c[:3, 3]
        uv = pc[:, :2] / pc[:, 2:] * f + [W / 2, H / 2]
        m = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.int32)), 1)
        poses.append(T)
        masks.append(m > 0)
    recon = Reconstruction(images=np.zeros((8, H, W, 3), np.uint8), K=np.stack([K] * 8),
                           cam_to_world=np.stack(poses), depth=np.zeros((8, H, W), np.float32),
                           conf=np.ones((8, H, W), np.float32))
    dets = [[{"label": "cup", "score": 0.9, "mask": m}] for m in masks]
    mesh, info = object_hull(recon, dets, 1, [0.0, 0.0], h, half_xy=0.07, voxel=0.003)
    assert mesh is not None and info["views"] == 8
    assert 0.115 < info["height"] < 0.14          # a hull from 8 views is a slight over-estimate
    assert 0.025 < info["radius"] < 0.045

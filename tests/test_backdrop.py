import numpy as np

from realsim.recon.base import Reconstruction
from realsim.scene.backdrop import Plane, fit_room, texture_plane


def _down_camera(x: float) -> np.ndarray:
    """OpenCV camera 1.5 m above the floor looking straight down (image x = world x)."""
    T = np.eye(4)
    T[:3, :3] = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)
    T[:3, 3] = [x, 0.0, 1.5]
    return T


def test_floor_texel_is_median_of_views_and_ignores_occluded():
    H, W = 60, 80
    K = np.array([[60.0, 0, W / 2], [0, 60.0, H / 2], [0, 0, 1]])
    imgs = np.full((3, H, W, 3), (200, 40, 40), np.uint8)
    imgs[2] = (0, 255, 0)                          # one view disagrees (a person walking through)
    depth = np.zeros((3, H, W), np.float32)
    depth[1] = 0.5                                 # something 0.5 m in front of view 1: occluded there
    recon = Reconstruction(images=imgs, K=np.stack([K] * 3), depth=depth, conf=np.ones((3, H, W), np.float32),
                           cam_to_world=np.stack([_down_camera(0.0), _down_camera(0.02), _down_camera(-0.02)]))
    floor = Plane("floor", np.array([-0.3, -0.3, 0.0]), np.array([0.6, 0, 0]), np.array([0, 0.6, 0]))
    tex, cov = texture_plane(recon, floor, texel=0.05)
    assert cov[tex.shape[0] // 2, tex.shape[1] // 2]
    # View 1 is occluded, so two views remain (red, green): the median sits between; with all three
    # unoccluded it would be red. Make view 1 visible and check the median rejects the outlier.
    recon.depth[:] = 0
    tex, cov = texture_plane(recon, floor, texel=0.05)
    assert tuple(tex[tex.shape[0] // 2, tex.shape[1] // 2]) == (200, 40, 40)


def test_room_encloses_cameras():
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(-3, 3, (5000, 2)), rng.uniform(0, 2.4, 5000)]
    cams = np.array([[4.0, 0.0, 1.5], [0.0, -1.0, 1.5]])
    planes, info = fit_room(pts, cams, {"center": [0.0, 0.0], "yaw": 0.0, "size": [1.0, 1.0]})
    assert info["bounds"]["xmax"] > 4.0
    assert len(planes) == 6
    centre = np.array([0.0, 0.0, 1.2])
    for p in planes:                               # every plane faces into the room
        assert np.dot(p.normal, centre - (p.origin + 0.5 * (p.u + p.v))) > 0

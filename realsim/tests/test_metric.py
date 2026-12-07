import numpy as np

from realsim.recon.base import Reconstruction
from realsim.recon.metric import estimate_scale_correction


def test_scale_correction_from_object_sizes():
    """A phone that measures twice its real size means the world is 2x too big."""
    H, W, f = 480, 640, 500.0
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float)   # looking straight down
    T[:3, 3] = [0, 0, 0.74 + 1.6]                                       # 1.6 units above the desk
    depth = np.full((1, H, W), 1.6, np.float32)
    mask = np.zeros((H, W), bool)
    # 0.30 x 0.144 units on the desk -> pixels at depth 1.6
    hw, hh = int(0.30 / 2 * f / 1.6), int(0.144 / 2 * f / 1.6)
    mask[H // 2 - hh:H // 2 + hh, W // 2 - hw:W // 2 + hw] = True
    recon = Reconstruction(images=np.zeros((1, H, W, 3), np.uint8), K=K[None], cam_to_world=T[None],
                           depth=depth, conf=np.ones((1, H, W), np.float32))
    dets = [[{"label": "cell phone", "score": 0.9, "mask": mask}]]
    rep = estimate_scale_correction(recon, dets, 1, 0.74)
    assert abs(rep["correction"] - 0.5) < 0.06
    lo, hi = rep["camera_check_correction_range"]
    assert lo < rep["correction"] < hi            # 0.8 m above the desk once corrected: plausible

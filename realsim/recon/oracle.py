"""Oracle backend for synthetic captures: true poses + rendered depth, deliberately degraded.

It stands in for MapAnything on CPU. To exercise the same downstream code paths a real model does,
it hands back the scene in an arbitrary frame (random rotation, translation, optionally scale) with
depth noise, edge dropout and pose jitter, so alignment, fusion and cleanup all have real work to do.
"""

from __future__ import annotations

import os
from pathlib import Path

import imageio.v3 as iio
import numpy as np

from realsim.geometry import cam_pose_cv_to_mujoco, homogeneous, scale_intrinsics
from realsim.project import read_json
from realsim.recon.base import Backend, Reconstruction

os.environ.setdefault("MUJOCO_GL", "egl")


class OracleBackend(Backend):
    name = "oracle"

    def __init__(self, capture_dir: str | Path, depth_noise: float = 0.01, pose_noise_m: float = 0.003,
                 scramble_frame: bool = True, metric: bool = True, seed: int = 0):
        self.capture_dir = Path(capture_dir)
        self.depth_noise = depth_noise
        self.pose_noise_m = pose_noise_m
        self.scramble_frame = scramble_frame
        self.metric = metric
        self.rng = np.random.default_rng(seed)

    def _error_field(self, shape) -> np.ndarray:
        """Multiplicative depth error shaped like a feed-forward model's: a per-frame scale error,
        a smooth low-frequency warp, and a little per-pixel noise (sum ~ depth_noise)."""
        from scipy.ndimage import gaussian_filter, zoom

        h, w = shape
        coarse = self.rng.standard_normal((6, 8))
        smooth = zoom(gaussian_filter(coarse, 1.0), (h / 6, w / 8), order=1)[:h, :w]
        smooth = smooth / (smooth.std() + 1e-9)
        field = (1 + self.depth_noise * (0.5 * self.rng.standard_normal() + 0.5 * smooth)
                 + 0.3 * self.depth_noise * self.rng.standard_normal(shape))
        return field.astype(np.float32)

    def reconstruct(self, frame_paths: list[Path]) -> Reconstruction:
        import mujoco
        from scipy.ndimage import binary_erosion, sobel
        from scipy.spatial.transform import Rotation

        gt = np.load(self.capture_dir / "ground_truth.npz")
        index = read_json(frame_paths[0].parent / "index.json")
        by_file = {f["file"]: f["video_frame"] for f in index["frames"]}

        xml = (self.capture_dir / "ground_truth.xml").read_text()
        xml = xml.replace("<worldbody>", f'<worldbody><camera name="probe" fovy="{float(gt["fovy"])}"/>', 1)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        h0, w0 = int(gt["height"]), int(gt["width"])
        renderer = mujoco.Renderer(model, h0, w0)
        renderer.enable_depth_rendering()
        cam = model.camera("probe").id

        images, Ks, poses, depths, confs = [], [], [], [], []
        for path in frame_paths:
            img = iio.imread(path)
            P = gt["cam_to_world"][by_file[path.name]].copy()
            pos, quat = cam_pose_cv_to_mujoco(P)
            model.cam_pos[cam], model.cam_quat[cam] = pos, quat
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            depth = renderer.render().astype(np.float32)          # MuJoCo returns z-depth in metres
            if depth.shape != img.shape[:2]:
                import cv2
                depth = cv2.resize(depth, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            edges = np.hypot(sobel(depth, 0), sobel(depth, 1)) > 0.05
            conf = 1.0 + 4.0 * binary_erosion(~edges, iterations=2).astype(np.float32)
            depth = depth * self._error_field(depth.shape)
            depth[edges & (self.rng.random(depth.shape) < 0.7)] = 0
            depth[depth > 8.0] = 0
            P[:3, 3] += self.rng.normal(0, self.pose_noise_m, 3)
            images.append(img)
            Ks.append(scale_intrinsics(gt["K"], img.shape[1] / w0, img.shape[0] / h0))
            poses.append(P)
            depths.append(depth)
            confs.append(conf)
        renderer.close()

        recon = Reconstruction(images=np.stack(images), K=np.stack(Ks), cam_to_world=np.stack(poses),
                               depth=np.stack(depths), conf=np.stack(confs),
                               frame_files=[p.name for p in frame_paths], metric=self.metric,
                               backend=self.name)
        if self.scramble_frame:
            # Express everything relative to the first camera, as feed-forward models do.
            first = np.linalg.inv(recon.cam_to_world[0])
            jitter = homogeneous(Rotation.from_euler("xyz", self.rng.normal(0, 0.05, 3)).as_matrix(),
                                 self.rng.normal(0, 0.05, 3))
            scale = 1.0 if self.metric else float(self.rng.uniform(0.3, 3.0))
            recon.apply_similarity(jitter @ first, scale)
        return recon

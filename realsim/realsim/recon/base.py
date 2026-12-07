"""The reconstruction contract every backend produces.

A Reconstruction is a set of posed RGB-D views: per keyframe the image, intrinsics, an OpenCV
camera-to-world pose, a z-depth map and a per-pixel confidence. Everything downstream (fusion,
meshing, texturing, retrieval for enhancement) uses only this, so backends are interchangeable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Reconstruction:
    images: np.ndarray            # (N, H, W, 3) uint8
    K: np.ndarray                 # (N, 3, 3)
    cam_to_world: np.ndarray      # (N, 4, 4) OpenCV convention
    depth: np.ndarray             # (N, H, W) float32 z-depth, metres once aligned; 0 = invalid
    conf: np.ndarray              # (N, H, W) float32, higher is better
    frame_files: list[str] = field(default_factory=list)
    metric: bool = False          # True if the backend predicts metric scale
    backend: str = ""

    @property
    def n(self) -> int:
        return len(self.images)

    @property
    def hw(self) -> tuple[int, int]:
        return self.images.shape[1], self.images.shape[2]

    def world_to_cam(self, i: int) -> np.ndarray:
        return np.linalg.inv(self.cam_to_world[i])

    def apply_similarity(self, T: np.ndarray, scale: float) -> None:
        """World points p -> T @ (scale * p). Depth scales by `scale`."""
        for i in range(self.n):
            P = self.cam_to_world[i].copy()
            P[:3, 3] *= scale
            self.cam_to_world[i] = T @ P
        self.depth = self.depth * scale

    def save(self, path: Path) -> None:
        np.savez_compressed(path, images=self.images, K=self.K, cam_to_world=self.cam_to_world,
                            depth=self.depth.astype(np.float32), conf=self.conf.astype(np.float16),
                            frame_files=np.array(self.frame_files), metric=self.metric,
                            backend=self.backend)

    @classmethod
    def load(cls, path: Path) -> "Reconstruction":
        z = np.load(path, allow_pickle=False)
        return cls(images=z["images"], K=z["K"], cam_to_world=z["cam_to_world"], depth=z["depth"],
                   conf=z["conf"].astype(np.float32), frame_files=[str(f) for f in z["frame_files"]],
                   metric=bool(z["metric"]), backend=str(z["backend"]))


class Backend:
    name = "base"
    metric = False

    def reconstruct(self, frame_paths: list[Path]) -> Reconstruction:
        raise NotImplementedError


def get_backend(name: str, **kwargs) -> Backend:
    if name == "mapanything":
        from realsim.recon.mapanything import MapAnythingBackend
        return MapAnythingBackend(**kwargs)
    if name == "vggt":
        from realsim.recon.vggt import VGGTBackend
        return VGGTBackend(**kwargs)
    if name == "colmap":
        from realsim.recon.colmap_mono import ColmapMonoBackend
        return ColmapMonoBackend(**kwargs)
    if name == "oracle":
        from realsim.recon.oracle import OracleBackend
        return OracleBackend(**kwargs)
    raise ValueError(f"unknown reconstruction backend {name!r} (mapanything, vggt, colmap, oracle)")

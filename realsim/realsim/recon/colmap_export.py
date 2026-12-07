"""Write the reconstruction as a COLMAP text model, so any Gaussian-splat trainer can use it.

gsplat's simple_trainer, nerfstudio's splatfacto and Brush all read COLMAP sparse models. Poses are
already aligned and metric, so the trained splat lands in the same frame as the MuJoCo scene.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import imageio.v3 as iio
import numpy as np

from realsim.geometry import mat_to_quat, read_ply
from realsim.recon.base import Reconstruction


def export_colmap(recon: Reconstruction, points_ply: Path, out: Path, max_points: int = 200_000) -> Path:
    sparse = out / "sparse" / "0"
    images_dir = out / "images"
    if out.exists():
        shutil.rmtree(out)
    sparse.mkdir(parents=True)
    images_dir.mkdir(parents=True)

    H, W = recon.hw
    with open(sparse / "cameras.txt", "w") as f:
        f.write("# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n")
        for i in range(recon.n):
            K = recon.K[i]
            f.write(f"{i + 1} PINHOLE {W} {H} {K[0, 0]} {K[1, 1]} {K[0, 2]} {K[1, 2]}\n")
    with open(sparse / "images.txt", "w") as f:
        f.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n")
        for i in range(recon.n):
            w2c = np.linalg.inv(recon.cam_to_world[i])
            q = mat_to_quat(w2c[:3, :3])
            t = w2c[:3, 3]
            name = f"{i:04d}.png"
            iio.imwrite(images_dir / name, recon.images[i])
            f.write(f"{i + 1} {q[0]} {q[1]} {q[2]} {q[3]} {t[0]} {t[1]} {t[2]} {i + 1} {name}\n\n")
    pts, cols = read_ply(points_ply)
    if cols is None:
        cols = np.full((len(pts), 3), 128)
    if len(pts) > max_points:
        keep = np.random.default_rng(0).choice(len(pts), max_points, replace=False)
        pts, cols = pts[keep], cols[keep]
    with open(sparse / "points3D.txt", "w") as f:
        f.write("# POINT3D_ID X Y Z R G B ERROR TRACK[]\n")
        for j, (p, c) in enumerate(zip(pts, cols)):
            f.write(f"{j + 1} {p[0]} {p[1]} {p[2]} {int(c[0])} {int(c[1])} {int(c[2])} 0\n")
    return out

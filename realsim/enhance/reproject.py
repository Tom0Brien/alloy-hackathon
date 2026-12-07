"""Bring the real video into the robot's view: retrieval by view overlap, then depth reprojection.

We know, for every frame the robot camera records, its exact pose and per-pixel depth (from the
simulator), and for every reference keyframe its pose and depth (from the reconstruction). So for
each static scene pixel the robot sees, we can look up the real photo pixels of that same 3D point.

retrieve(): rank reference frames by how much of the robot's view they see (visibility-tested) and
            how similar their viewing direction is.
reproject(): per pixel, blend the colours the top references saw at that 3D point, keeping only
            references whose depth agrees (not occluded) — then re-apply the robot's shadow shading.

This is the backbone of enhancement: the image model then only has to fix gaps, seams and lighting
rather than invent the room, which is what keeps it faithful to the real scene.
"""

from __future__ import annotations

import cv2
import numpy as np

from realsim.geometry import backproject
from realsim.recon.base import Reconstruction


def _sample(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinear lookup of img at float pixel coords uv (N, 2) = (x, y)."""
    H, W = img.shape[:2]
    x = np.clip(uv[:, 0], 0, W - 1.001)
    y = np.clip(uv[:, 1], 0, H - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    im = img.astype(np.float32)
    return (im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x0 + 1] * fx * (1 - fy) +
            im[y0 + 1, x0] * (1 - fx) * fy + im[y0 + 1, x0 + 1] * fx * fy)


def _project(recon: Reconstruction, j: int, X: np.ndarray):
    w2c = np.linalg.inv(recon.cam_to_world[j])
    pc = X @ w2c[:3, :3].T + w2c[:3, 3]
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = pc[:, :2] / z[:, None] * np.diag(recon.K[j])[:2] + recon.K[j][:2, 2]
    H, W = recon.hw
    inside = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
    return uv, z, inside


def _visible(recon: Reconstruction, j: int, uv, z, inside, tol_rel: float = 0.04, tol_abs: float = 0.03):
    vis = np.zeros(len(z), bool)
    idx = np.flatnonzero(inside)
    d = recon.depth[j][uv[idx, 1].astype(int), uv[idx, 0].astype(int)]
    vis[idx] = (d > 0) & (np.abs(d - z[idx]) < np.maximum(tol_abs, tol_rel * z[idx]))
    return vis


def retrieve(recon: Reconstruction, cam_to_world: np.ndarray, K: np.ndarray, depth: np.ndarray, static: np.ndarray,
             k: int = 3, samples: int = 3000, seed: int = 0) -> list[tuple[int, float]]:
    rng = np.random.default_rng(seed)
    d = np.where(static, depth, 0).astype(np.float32)
    X, _ = backproject(K, d, cam_to_world)
    if len(X) == 0:
        return []
    if len(X) > samples:
        X = X[rng.choice(len(X), samples, replace=False)]
    c0 = cam_to_world[:3, 3]
    ray0 = X - c0
    ray0 /= np.linalg.norm(ray0, axis=1, keepdims=True)
    scores = []
    for j in range(recon.n):
        uv, z, inside = _project(recon, j, X)
        vis = _visible(recon, j, uv, z, inside)
        if not vis.any():
            scores.append((j, 0.0))
            continue
        ray = X[vis] - recon.cam_to_world[j][:3, 3]
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        cos = np.einsum("ij,ij->i", ray, ray0[vis]).clip(0, 1)
        scores.append((j, float(vis.mean() * np.mean(cos ** 4))))
    scores.sort(key=lambda s: -s[1])
    return [s for s in scores[:k] if s[1] > 0]


def reproject(recon: Reconstruction, refs: list[int], cam_to_world: np.ndarray, K: np.ndarray, depth: np.ndarray,
              static: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Real colours for static pixels. Returns (rgb float32 HxWx3, weight HxW; 0 = no reference saw it)."""
    H, W = depth.shape
    d = np.where(static, depth, 0).astype(np.float32)
    X, rc = backproject(K, d, cam_to_world)
    acc = np.zeros((len(X), 3), np.float64)
    wsum = np.zeros(len(X))
    c0 = cam_to_world[:3, 3]
    ray0 = X - c0
    ray0 /= np.linalg.norm(ray0, axis=1, keepdims=True) + 1e-9
    for j in refs:
        uv, z, inside = _project(recon, j, X)
        vis = _visible(recon, j, uv, z, inside)
        if not vis.any():
            continue
        ray = X[vis] - recon.cam_to_world[j][:3, 3]
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        w = np.einsum("ij,ij->i", ray, ray0[vis]).clip(0, 1) ** 8 + 1e-3
        acc[vis] += _sample(recon.images[j], uv[vis]).astype(np.float64) * w[:, None]
        wsum[vis] += w
    rgb = np.zeros((H, W, 3), np.float32)
    weight = np.zeros((H, W), np.float32)
    ok = wsum > 0
    rgb[rc[ok, 0], rc[ok, 1]] = (acc[ok] / wsum[ok, None]).astype(np.float32)
    weight[rc[ok, 0], rc[ok, 1]] = np.minimum(wsum[ok], 1.0)
    return rgb, weight


def composite_frame(sim_rgb: np.ndarray, real_rgb: np.ndarray, weight: np.ndarray, shade: np.ndarray | None,
                    feather: int = 2) -> np.ndarray:
    """Real pixels where available (with the robot's shadow re-applied), the simulator elsewhere."""
    w = weight.copy()
    if feather:
        w = cv2.erode(w, np.ones((3, 3), np.uint8), iterations=feather)
        w = cv2.GaussianBlur(w, (0, 0), feather)
    real = real_rgb
    if shade is not None:
        real = real * np.clip(shade.astype(np.float32) / 200.0, 0.15, 1.2)[..., None]
    out = sim_rgb.astype(np.float32) * (1 - w[..., None]) + real * w[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)

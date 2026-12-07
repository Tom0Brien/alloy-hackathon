"""CPU reconstruction for real videos: COLMAP structure-from-motion + monocular depth aligned to it.

COLMAP (pycolmap) gives accurate camera poses and a sparse point cloud from SIFT matches. A monocular
depth network (MiDaS v2.1 small, ONNX, CPU) gives dense but scale-free relative inverse depth. Each
frame's prediction is aligned to that frame's own COLMAP points (robust affine fit in inverse depth),
so dense depth agrees with the multi-view geometry; TSDF fusion then averages out per-frame errors.

This is the classic "SfM + aligned mono depth" recipe: slower and rougher than MapAnything on a GPU,
but it runs anywhere and its geometry is anchored by real multi-view constraints. Not metric: give
`--table-height` (floor in view) or `--scale`.
"""

from __future__ import annotations

import os
import shutil
import urllib.request
from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np

from realsim.recon.base import Backend, Reconstruction

MIDAS_URL = "https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx"


def _model_path() -> Path:
    path = Path(os.environ.get("REALSIM_MODELS", Path(__file__).resolve().parents[2] / "third_party" / "models"))
    path = path / "midas_v21_small.onnx"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MIDAS_URL, path)
    return path


MIDAS_REPO = "https://github.com/isl-org/MiDaS.git"
DPT_URLS = {"dpt_hybrid_384": "https://github.com/isl-org/MiDaS/releases/download/v3/dpt_hybrid_384.pt",
            "dpt_beit_large_384": "https://github.com/isl-org/MiDaS/releases/download/v3_1/dpt_beit_large_384.pt",
            "dpt_swin2_large_384": "https://github.com/isl-org/MiDaS/releases/download/v3_1/dpt_swin2_large_384.pt"}


class DPTDepth:
    """MiDaS v3 / v3.1 DPT models (PyTorch, CPU or GPU): much better relative depth than v2.1 small."""

    def __init__(self, model_type: str = "dpt_hybrid_384"):
        import subprocess
        import sys

        import torch

        root = Path(__file__).resolve().parents[2] / "third_party"
        repo = Path(os.environ.get("REALSIM_MIDAS_REPO", root / "MiDaS"))
        if not repo.exists():
            subprocess.run(["git", "clone", "--depth", "1", MIDAS_REPO, str(repo)], check=True)
        weights = root / "models" / f"{model_type}.pt"
        if not weights.exists():
            weights.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(DPT_URLS[model_type], weights)
        sys.path.insert(0, str(repo))
        from midas.model_loader import load_model

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.transform, _, _ = load_model(self.device, str(weights), model_type, optimize=False)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        x = self.transform({"image": rgb.astype(np.float32) / 255.0})["image"]
        with self.torch.no_grad():
            out = self.model(self.torch.from_numpy(x).to(self.device)[None])
        return cv2.resize(out[0].cpu().numpy(), (w, h), interpolation=cv2.INTER_CUBIC)


def make_depth_model(name: str):
    if name == "midas_small":
        return MonoDepth()
    return DPTDepth(name)


class MonoDepth:
    """MiDaS v2.1 small (ONNX): relative inverse depth (larger = nearer). Fast, rough."""

    def __init__(self):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(_model_path()), providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        self.size = int(shape[-1]) if isinstance(shape[-1], int) else 256

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        x = cv2.resize(rgb, (self.size, self.size), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
        x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        out = self.session.run(None, {self.input: x.transpose(2, 0, 1)[None].astype(np.float32)})[0]
        return cv2.resize(out.reshape(self.size, self.size), (w, h), interpolation=cv2.INTER_CUBIC)


def align_inverse_depth(pred: np.ndarray, uv: np.ndarray, z: np.ndarray, iters: int = 10):
    """Fit 1/z ~ a * pred + b with Huber reweighting. Returns (a, b, median relative depth error)."""
    m = pred[np.clip(uv[:, 1].astype(int), 0, pred.shape[0] - 1), np.clip(uv[:, 0].astype(int), 0, pred.shape[1] - 1)]
    t = 1.0 / z
    w = np.ones(len(t))
    A = np.column_stack([m, np.ones_like(m)])
    a, b = 1.0, 0.0
    for _ in range(iters):
        sw = np.sqrt(w)
        (a, b), *_ = np.linalg.lstsq(A * sw[:, None], t * sw, rcond=None)
        r = np.abs(A @ [a, b] - t)
        s = 1.4826 * np.median(r) + 1e-9
        w = np.where(r < 1.5 * s, 1.0, 1.5 * s / r)
    fit = A @ [a, b]
    ok = fit > 0
    rel = np.median(np.abs(1.0 / fit[ok] - z[ok]) / z[ok]) if ok.any() else np.inf
    return float(a), float(b), float(rel)


def local_scale_field(shape, uv: np.ndarray, log_ratio: np.ndarray, sigma_frac: float = 0.18,
                      prior: float = 3.0) -> np.ndarray:
    """Smooth per-pixel log-scale correction from sparse residuals (Gaussian-weighted, shrunk to 0
    where there are few points). Mono depth is right up to a smooth warp, not just an affine map."""
    h, w = shape
    gh, gw = max(4, h // 16), max(4, w // 16)
    gy, gx = np.mgrid[0:gh, 0:gw]
    cx = (gx + 0.5) * w / gw
    cy = (gy + 0.5) * h / gh
    sigma = sigma_frac * max(h, w)
    d2 = (cx[..., None] - uv[:, 0]) ** 2 + (cy[..., None] - uv[:, 1]) ** 2
    wgt = np.exp(-d2 / (2 * sigma ** 2))
    field = (wgt * log_ratio).sum(-1) / (wgt.sum(-1) + prior)
    return cv2.resize(field.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)


def multiview_consistency(depths, Ks, poses, neighbours: int = 4, tol: float = 0.04, stride: int = 1):
    """Per-pixel count of nearby views whose depth agrees (|dz| < tol * z) at the reprojected point."""
    n = len(depths)
    centres = np.array([P[:3, 3] for P in poses])
    counts = []
    for i in range(n):
        H, W = depths[i].shape
        order = np.argsort(np.linalg.norm(centres - centres[i], axis=1))[1:neighbours + 1]
        rows, cols = np.mgrid[0:H:stride, 0:W:stride]
        z = depths[i][rows, cols]
        x = (cols + 0.5 - Ks[i][0, 2]) / Ks[i][0, 0] * z
        y = (rows + 0.5 - Ks[i][1, 2]) / Ks[i][1, 1] * z
        X = np.stack([x, y, z], -1).reshape(-1, 3) @ poses[i][:3, :3].T + poses[i][:3, 3]
        count = np.zeros(X.shape[0], np.int32)
        for j in order:
            w2c = np.linalg.inv(poses[j])
            pc = X @ w2c[:3, :3].T + w2c[:3, 3]
            zj = pc[:, 2]
            ok = zj > 1e-6
            u = np.where(ok, pc[:, 0] / np.maximum(zj, 1e-6) * Ks[j][0, 0] + Ks[j][0, 2], -1).astype(int)
            v = np.where(ok, pc[:, 1] / np.maximum(zj, 1e-6) * Ks[j][1, 1] + Ks[j][1, 2], -1).astype(int)
            Hj, Wj = depths[j].shape
            ok &= (u >= 0) & (u < Wj) & (v >= 0) & (v < Hj)
            dj = np.zeros_like(zj)
            dj[ok] = depths[j][v[ok], u[ok]]
            count += (ok & (dj > 0) & (np.abs(dj - zj) < tol * zj)).astype(np.int32)
        counts.append(count.reshape(rows.shape))
    return counts


class ColmapMonoBackend(Backend):
    name = "colmap"
    metric = False

    def __init__(self, max_image_size: int = 1600, min_track: int = 3, depth_model: str | None = None,
                 min_consistent: int = 2):
        self.max_image_size = max_image_size
        self.min_track = min_track
        self.depth_model = depth_model or os.environ.get("REALSIM_DEPTH_MODEL", "dpt_hybrid_384")
        self.min_consistent = min_consistent

    def reconstruct(self, frame_paths: list[Path]) -> Reconstruction:
        import pycolmap

        work = frame_paths[0].parent.parent / "recon" / "colmap_work"
        if work.exists():
            shutil.rmtree(work)
        (work / "sparse").mkdir(parents=True)
        image_dir = frame_paths[0].parent
        db = work / "database.db"
        reader = pycolmap.ImageReaderOptions()
        reader.camera_model = "PINHOLE"
        extraction = pycolmap.FeatureExtractionOptions()
        extraction.max_image_size = self.max_image_size
        extraction.use_gpu = False
        pycolmap.extract_features(db, image_dir, image_names=[p.name for p in frame_paths],
                                  camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader,
                                  extraction_options=extraction, device=pycolmap.Device.cpu)
        pycolmap.match_exhaustive(db, device=pycolmap.Device.cpu)
        maps = pycolmap.incremental_mapping(db, image_dir, work / "sparse")
        if not maps:
            raise RuntimeError("COLMAP could not register the frames (too little overlap or texture)")
        rec = max(maps.values(), key=lambda r: r.num_reg_images())

        try:
            depth_net = make_depth_model(self.depth_model)
        except ImportError:                        # no torch: fall back to the ONNX model
            depth_net = MonoDepth()
        by_name = {p.name: p for p in frame_paths}
        images, Ks, poses, depths, confs, names, fits = [], [], [], [], [], [], []
        for image in sorted(rec.images.values(), key=lambda im: im.name):
            if not image.has_pose:
                continue
            rgb = iio.imread(by_name[image.name])[..., :3]
            cam = rec.cameras[image.camera_id]
            K = cam.calibration_matrix()
            T = np.eye(4)
            T[:3, :] = image.cam_from_world().matrix()
            uv, X = [], []
            for p2d in image.points2D:
                if p2d.has_point3D():
                    pt = rec.points3D[p2d.point3D_id]
                    if pt.track.length() >= self.min_track:
                        uv.append(p2d.xy)
                        X.append(pt.xyz)
            if len(X) < 30:
                continue
            uv, X = np.array(uv), np.array(X)
            z = (X @ T[:3, :3].T + T[:3, 3])[:, 2]
            keep = z > 0
            pred = depth_net(rgb)
            a, b, rel = align_inverse_depth(pred, uv[keep], z[keep])
            inv = a * pred + b
            zmax = np.percentile(z[keep], 99) * 3
            depth = np.where(inv > 1.0 / zmax, 1.0 / np.maximum(inv, 1e-9), 0.0).astype(np.float32)
            # Spatially varying correction toward the COLMAP points (smooth log-scale field).
            pz = depth[np.clip(uv[keep, 1].astype(int), 0, depth.shape[0] - 1),
                       np.clip(uv[keep, 0].astype(int), 0, depth.shape[1] - 1)]
            ok = pz > 0
            log_ratio = np.clip(np.log(z[keep][ok] / pz[ok]), -0.5, 0.5)
            depth = depth * np.exp(local_scale_field(depth.shape, uv[keep][ok], log_ratio))
            pz2 = depth[np.clip(uv[keep, 1].astype(int), 0, depth.shape[0] - 1),
                        np.clip(uv[keep, 0].astype(int), 0, depth.shape[1] - 1)]
            rel = float(np.median(np.abs(pz2[ok] - z[keep][ok]) / z[keep][ok]))
            gx, gy = cv2.Sobel(depth, cv2.CV_32F, 1, 0), cv2.Sobel(depth, cv2.CV_32F, 0, 1)
            edge = np.hypot(gx, gy) / np.maximum(depth, 1e-6)
            conf = (1.0 / (1.0 + 4.0 * edge)) / (1.0 + 10.0 * rel)
            images.append(rgb)
            Ks.append(K)
            poses.append(np.linalg.inv(T))
            depths.append(depth)
            confs.append(conf.astype(np.float32))
            names.append(image.name)
            fits.append(rel)
        if len(images) < 3:
            raise RuntimeError("too few frames with usable depth")
        # Keep only depth that other views confirm; mono depth is per-frame and can contradict itself.
        counts = multiview_consistency(depths, Ks, poses)
        kept = []
        for k in range(len(depths)):
            good = counts[k] >= self.min_consistent
            depths[k] = np.where(good, depths[k], 0.0).astype(np.float32)
            confs[k] = (confs[k] * np.clip(counts[k] / 4.0, 0, 1)).astype(np.float32)
            kept.append(float(good.mean()))
        self.stats = {"registered": rec.num_reg_images(), "frames": len(frame_paths), "points": rec.num_points3D(),
                      "reprojection_error_px": float(rec.compute_mean_reprojection_error()),
                      "median_depth_fit_error": float(np.median(fits)), "depth_model": type(depth_net).__name__,
                      "consistent_pixel_fraction": float(np.mean(kept))}
        return Reconstruction(images=np.stack(images), K=np.stack(Ks), cam_to_world=np.stack(poses),
                              depth=np.stack(depths), conf=np.stack(confs), frame_files=names, metric=False,
                              backend=self.name)

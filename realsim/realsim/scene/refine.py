"""Object refinement: one clean, closed, sharply textured mesh per object.

Object pieces cut from the scene-wide MVS mesh inherit its problems. A laptop's 1.5 cm keyboard is
lost in the desk's centimetre of depth noise, so the laptop becomes a floating lid. Neighbours share
faces, and crumbs and holes remain. This stage rebuilds each object from evidence that belongs to it
alone, and nothing in it is specific to a scene or to an object class:

1. **Label the dense points by their masks** (point-level mask lifting). Every dense MVS point near
   the work surface is projected into each frame that has detections. Where it is visible (z-test
   against the reconstruction's depth) and falls inside an instance mask, it votes for the object
   that mask shows. A mask is matched to an object by how many of that object's points it covers.
   A keyboard is inside the laptop's mask in every view, however close it lies to the desk, so it
   joins its lid. A can beside the laptop votes for the can.
2. **Surface.** Each object's points (largest spatial cluster, statistical outliers removed) go
   through screened Poisson reconstruction. The result is trimmed where point support is thin,
   cropped to the object's extent and the desk, and simplified.
3. **Texture.** The surface is baked from the full-resolution frames, each face from its best view,
   with exposure gains and glare rejection (scene/texture.py).
"""

from __future__ import annotations

import json

import numpy as np
import trimesh

from realsim.project import Run
from realsim.recon.base import Reconstruction


def load_dense_cloud(run: Run, mvs_dir: str = "mvs") -> dict | None:
    """OpenMVS's dense cloud in the aligned (metric, gravity-up) frame; cached as recon/dense.npz."""
    cache = run.recon / "dense.npz"
    ply = run.recon / mvs_dir / "scene_dense.ply"
    al_path = run.recon / "alignment.json"
    newer = max(ply.stat().st_mtime if ply.exists() else 0, al_path.stat().st_mtime if al_path.exists() else 0)
    if cache.exists() and cache.stat().st_mtime > newer:
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    if not ply.exists():
        return None
    import open3d as o3d

    pc = o3d.io.read_point_cloud(str(ply))
    al = json.loads((run.recon / "alignment.json").read_text())
    T = np.asarray(al["transform"])
    s = float(al["scale"])
    P = (np.asarray(pc.points) * s) @ T[:3, :3].T + T[:3, 3]
    N = np.asarray(pc.normals) @ T[:3, :3].T if pc.has_normals() else np.zeros_like(P)
    C = (np.asarray(pc.colors) * 255).astype(np.uint8) if pc.has_colors() else np.full(P.shape, 128, np.uint8)
    out = {"points": P.astype(np.float32), "normals": N.astype(np.float32), "colors": C}
    np.savez_compressed(cache, **out)
    return out


def hires_recon(run: Run, recon: Reconstruction, every: int = 2) -> Reconstruction:
    """The working reconstruction with the full-resolution undistorted frames (every `every`-th)."""
    import cv2

    img_dir = run.recon / "mvs_ws" / "images"
    if not recon.frame_files or not img_dir.exists():
        return recon
    ids = list(range(0, recon.n, every))
    imgs, Ks, depths = [], [], []
    for i in ids:
        path = img_dir / recon.frame_files[i]
        if not path.exists():
            return recon
        im = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        if imgs and im.shape != imgs[0].shape:
            im = cv2.resize(im, (imgs[0].shape[1], imgs[0].shape[0]))
        sy, sx = im.shape[0] / recon.hw[0], im.shape[1] / recon.hw[1]
        K = recon.K[i].copy()
        K[0] *= sx
        K[1] *= sy
        imgs.append(im)
        Ks.append(K)
        depths.append(cv2.resize(recon.depth[i], (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST))
    hw = imgs[0].shape[:2]
    return Reconstruction(images=np.stack(imgs), K=np.stack(Ks), cam_to_world=recon.cam_to_world[ids],
                          depth=np.stack(depths), conf=np.ones((len(ids),) + hw, np.float32),
                          frame_files=[recon.frame_files[i] for i in ids], metric=recon.metric,
                          backend=recon.backend)


def _project(recon: Reconstruction, i: int, P: np.ndarray):
    w2c = np.linalg.inv(recon.cam_to_world[i])
    pc = P @ w2c[:3, :3].T + w2c[:3, 3]
    z = pc[:, 2]
    K = recon.K[i]
    u = np.round(pc[:, 0] / np.maximum(z, 1e-6) * K[0, 0] + K[0, 2]).astype(int)
    v = np.round(pc[:, 1] / np.maximum(z, 1e-6) * K[1, 1] + K[1, 2]).astype(int)
    H, W = recon.hw
    ok = (z > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return u, v, z, ok


def label_points(P: np.ndarray, recon: Reconstruction, detections, stride: int, clusters: list[np.ndarray],
                 depth_tol: float = 0.02, min_cover: float = 0.3, min_frac: float = 0.7,
                 erode_px: int = 4) -> np.ndarray:
    """Object index per point (-1: none) by multi-view mask voting; see the module docstring."""
    K = len(clusters)
    votes = np.zeros((len(P), K), np.int16)
    seen = np.zeros(len(P), np.int16)
    rng = np.random.default_rng(0)
    samples = [c[rng.choice(len(c), min(len(c), 400), replace=False)] for c in clusters]
    for fi, dets in enumerate(detections):
        i = fi * stride
        if i >= recon.n or not dets:
            continue
        u, v, z, ok = _project(recon, i, P)
        idx = np.flatnonzero(ok)
        d = recon.depth[i, v[idx], u[idx]]
        vis = idx[(d > 0) & (np.abs(d - z[idx]) < depth_tol + 0.01 * z[idx])]
        seen[vis] += 1
        # Which object each mask shows: the one whose points it covers best.
        proj = [_project(recon, i, s) for s in samples]
        for det in dets:
            m = det["mask"]
            if erode_px:
                # Mask edges spill a few pixels onto the desk behind; only the core votes.
                import cv2

                m = cv2.erode(m.astype(np.uint8), np.ones((2 * erode_px + 1,) * 2, np.uint8)) > 0
            best, cover = -1, min_cover
            for k, (su, sv, sz, sok) in enumerate(proj):
                if sok.sum() < 10:
                    continue
                f = m[sv[sok], su[sok]].mean()
                if f > cover:
                    best, cover = k, f
            if best < 0:
                continue
            hit = vis[m[v[vis], u[vis]]]
            votes[hit, best] += 1
    lab = votes.argmax(1)
    vmax = votes.max(1)
    # A point must be inside the object's mask in most views that see it: points on the desk next
    # to an object fall inside its mask only from some angles.
    lab[(vmax < 3) | (vmax < min_frac * np.maximum(seen, 1))] = -1
    return lab


def object_surface(P: np.ndarray, N: np.ndarray, surface_h: float, poisson_depth: int = 9,
                   max_faces: int = 25_000) -> tuple[trimesh.Trimesh | None, dict]:
    """Screened Poisson surface of one object's points, trimmed and cropped."""
    import open3d as o3d

    info = {"points": int(len(P))}
    if len(P) < 300:
        return None, info
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P.astype(np.float64)))
    pc.normals = o3d.utility.Vector3dVector(N.astype(np.float64))
    pc = pc.voxel_down_sample(0.0015)
    pc, _ = pc.remove_statistical_outlier(nb_neighbors=16, std_ratio=2.0)
    # Largest spatial cluster: stray points that voted for this object from elsewhere drop out.
    lab = np.asarray(pc.cluster_dbscan(eps=0.012, min_points=8))
    if (lab >= 0).any():
        sizes = np.bincount(lab[lab >= 0])
        keep = np.isin(lab, np.flatnonzero(sizes >= 0.2 * sizes.max()))
        pc = pc.select_by_index(np.flatnonzero(keep))
    Q = np.asarray(pc.points)
    if len(Q) < 300:
        return None, info
    lo, hi = Q.min(0) - 0.004, Q.max(0) + 0.004
    lo[2] = max(lo[2], surface_h)
    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=poisson_depth, linear_fit=True)
    dens = np.asarray(dens)
    mesh.remove_vertices_by_mask(dens < np.quantile(dens, 0.07))
    mesh = mesh.crop(o3d.geometry.AxisAlignedBoundingBox(lo, hi))
    if len(mesh.triangles) == 0:
        return None, info
    tm = trimesh.Trimesh(np.asarray(mesh.vertices), np.asarray(mesh.triangles), process=True)
    parts = tm.split(only_watertight=False)
    if len(parts) > 1:
        areas = np.array([p.area for p in parts])
        tm = trimesh.util.concatenate([p for p, a in zip(parts, areas) if a > 0.1 * areas.max()])
    if len(tm.faces) > max_faces:
        try:
            tm = tm.simplify_quadric_decimation(face_count=max_faces)
        except Exception:
            pass
    info.update({"faces": int(len(tm.faces)), "extents": np.round(tm.extents, 3).tolist()})
    return tm, info

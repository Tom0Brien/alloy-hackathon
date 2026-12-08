"""Object parse: rebuild each detected object from its silhouettes, not from stereo matches.

Multi-view stereo needs texture it can match between views. A can's printed side works, but its
silver top, a clear water bottle and a glossy phone do not. Their meshes come out as ragged lower
halves glued to whatever is behind them. Every frame's instance mask, however, outlines the whole
object. Intersecting those outlines over ~60 views (the visual hull, i.e. space carving) recovers the
full shape of exactly the objects that stereo loses, and separates the object from its neighbours.

Per object:
  1. Associate one mask per view: the instance mask that contains the object's projected axis.
  2. Carve a voxel grid around the object: a voxel survives if it projects inside the mask in
     (nearly) every view that sees it. A pixel outside the mask only carves if nothing nearer the
     camera is there (the scene depth is the z-test), so occluders do not bite holes in the hull.
  3. Marching cubes, then a light smoothing, gives a watertight mesh standing on the desk.
  4. It is baked with the video's own pixels (projective charts, scene/texture.py).
The hull also measures the object (height, radius) for its collider: a can is 13 cm tall again.
"""

from __future__ import annotations

import numpy as np
import trimesh

from realsim.recon.base import Reconstruction


def _associate(recon: Reconstruction, detections, stride: int, center: np.ndarray, labels: set[str] | None):
    """[(frame, mask)]: per view, the tightest instance mask containing the object's projected axis."""
    out = []
    H, W = recon.hw
    for fi, dets in enumerate(detections):
        i = fi * stride
        if i >= recon.n or not dets:
            continue
        w2c = np.linalg.inv(recon.cam_to_world[i])
        K = recon.K[i]
        pc = w2c[:3, :3] @ center + w2c[:3, 3]
        if pc[2] < 0.1:
            continue
        u, v = (K[:2, :2] @ (pc[:2] / pc[2]) + K[:2, 2]).astype(int)
        if not (0 <= u < W and 0 <= v < H):
            continue
        best = None
        for det in dets:
            if labels and det["label"] not in labels:
                continue
            m = det["mask"]
            if m[v, u]:
                area = int(m.sum())
                if best is None or area < best[0]:          # the tightest mask containing the axis
                    best = (area, m)
        if best is not None:
            out.append((i, best[1]))
    return out


def carve(recon: Reconstruction, views, lo: np.ndarray, hi: np.ndarray, voxel: float = 0.002,
          keep_frac: float = 0.9, occl_margin: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """Visual hull occupancy on a grid over [lo, hi]. Returns (occupancy bool grid, origin)."""
    shape = np.maximum(np.ceil((hi - lo) / voxel).astype(int), 2)
    g = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1).reshape(-1, 3)
    X = lo + (g + 0.5) * voxel
    inside = np.zeros(len(X), np.int16)
    seen = np.zeros(len(X), np.int16)
    H, W = recon.hw
    for i, mask in views:
        w2c = np.linalg.inv(recon.cam_to_world[i])
        K = recon.K[i]
        pc = X @ w2c[:3, :3].T + w2c[:3, 3]
        z = pc[:, 2]
        ok = z > 0.1
        u = np.round(pc[:, 0] / np.maximum(z, 1e-6) * K[0, 0] + K[0, 2]).astype(int)
        v = np.round(pc[:, 1] / np.maximum(z, 1e-6) * K[1, 1] + K[1, 2]).astype(int)
        ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
        idx = np.flatnonzero(ok)
        m = mask[v[idx], u[idx]]
        d = recon.depth[i, v[idx], u[idx]]
        # Outside the mask counts against a voxel only where the scene is not nearer the camera there
        # (otherwise the object is simply hidden behind something in this view).
        unoccluded = (d <= 0) | (d > z[idx] - occl_margin)
        counts = m | unoccluded
        seen[idx[counts]] += 1
        inside[idx[m]] += 1
    occ = (seen >= 3) & (inside >= keep_frac * seen)
    return occ.reshape(shape), lo


def object_hull(recon: Reconstruction, detections, stride: int, center_xy, surface_h: float,
                half_xy: float = 0.09, max_height: float = 0.4, labels: set[str] | None = None,
                voxel: float = 0.002, min_views: int = 6, neighbours=()) -> tuple[trimesh.Trimesh | None, dict]:
    """Visual-hull mesh of one object standing on the desk, in world coordinates. `neighbours` are
    the xy centres of nearby objects: a voxel nearer one of them than this object's centre belongs
    to it (two cans side by side often share one mask)."""
    from scipy import ndimage
    from skimage import measure

    c = np.array([center_xy[0], center_xy[1], surface_h + 0.03])
    views = _associate(recon, detections, stride, c, labels)
    info = {"views": len(views)}
    if len(views) < min_views:
        return None, info
    lo = np.array([c[0] - half_xy, c[1] - half_xy, surface_h + 0.001])
    hi = np.array([c[0] + half_xy, c[1] + half_xy, surface_h + max_height])
    occ, origin = carve(recon, views, lo, hi, voxel)
    if len(neighbours):
        nx, ny = occ.shape[:2]
        gx, gy = np.meshgrid(lo[0] + (np.arange(nx) + 0.5) * voxel, lo[1] + (np.arange(ny) + 0.5) * voxel,
                             indexing="ij")
        own = np.hypot(gx - c[0], gy - c[1])
        for q in neighbours:
            occ &= (own <= np.hypot(gx - q[0], gy - q[1]))[:, :, None]
    # The object is the component touching the desk nearest the axis.
    lab, n = ndimage.label(occ)
    if n == 0:
        return None, info
    base = lab[:, :, :3]
    ids, cnt = np.unique(base[base > 0], return_counts=True)
    if len(ids) == 0:
        return None, info
    ci = (np.array([c[0], c[1]]) - lo[:2]) / voxel
    best, bestd = None, np.inf
    for k in ids:
        pts = np.argwhere(base == k)[:, :2]
        d = np.min(np.linalg.norm(pts - ci, axis=1))
        if d < bestd:
            best, bestd = k, d
    obj = lab == best
    obj = ndimage.binary_opening(obj, iterations=1)
    obj = ndimage.binary_fill_holes(obj)
    if obj.sum() < 200:
        return None, info
    # Pad so the surface closes at the grid's faces (the bottom touches the desk).
    padded = np.pad(obj, 1)
    verts, faces, _, _ = measure.marching_cubes(padded.astype(np.float32), 0.5)
    verts = lo + (verts - 1 + 0.5) * voxel
    verts[:, 2] = np.maximum(verts[:, 2], surface_h)
    mesh = trimesh.Trimesh(verts, faces, process=True)
    trimesh.smoothing.filter_taubin(mesh, iterations=8)
    zz = np.argwhere(obj)
    height = float((zz[:, 2].max() + 1) * voxel + 0.001)
    xy = lo[:2] + (zz[:, :2] + 0.5) * voxel
    ctr = np.median(xy, 0)
    r = float(np.percentile(np.linalg.norm(xy - ctr, axis=1), 95))
    info.update({"height": round(height, 4), "radius": round(r, 4), "center": ctr.tolist(),
                 "voxels": int(obj.sum()), "faces": int(len(mesh.faces))})
    return mesh, info

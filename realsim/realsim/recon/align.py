"""Put the reconstruction into a gravity-aligned, metric frame with the floor at z = 0.

Feed-forward models return the scene relative to the first camera. We find horizontal planes with
RANSAC (constrained to normals near the cameras' average "up", since people hold phones upright),
take the floor as the lowest well-supported one and the work surface as the largest one above it,
then rotate, scale and translate so that the floor is z = 0, the work surface is centred on the
origin and its long side runs along +x.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from realsim.geometry import backproject, homogeneous, rotation_between, transform_points
from realsim.recon.base import Reconstruction


@dataclass
class Plane:
    normal: np.ndarray
    offset: float          # n . p = offset
    inliers: np.ndarray    # indices into the point set

    @property
    def count(self) -> int:
        return len(self.inliers)


@dataclass
class Alignment:
    transform: np.ndarray           # 4x4 applied after scaling
    scale: float
    floor_seen: bool
    work_surface_height: float | None
    work_surface_rect: dict | None  # centre, size, yaw of the work surface in the aligned frame
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return {"transform": self.transform.tolist(), "scale": self.scale, "floor_seen": self.floor_seen,
                "work_surface_height": self.work_surface_height, "work_surface_rect": self.work_surface_rect,
                "notes": self.notes}


def sample_points(recon: Reconstruction, per_view: int = 20000, conf_quantile: float = 0.3, seed: int = 0):
    rng = np.random.default_rng(seed)
    pts, cols = [], []
    for i in range(recon.n):
        conf = recon.conf[i]
        thr = np.quantile(conf[recon.depth[i] > 0], conf_quantile) if (recon.depth[i] > 0).any() else 0
        depth = np.where(conf >= thr, recon.depth[i], 0)
        stride = max(1, int(np.sqrt(depth.size / per_view)))
        p, rc = backproject(recon.K[i], depth, recon.cam_to_world[i], stride)
        pts.append(p)
        cols.append(recon.images[i][rc[:, 0], rc[:, 1]])
    pts, cols = np.concatenate(pts), np.concatenate(cols)
    if len(pts) > 400_000:
        keep = rng.choice(len(pts), 400_000, replace=False)
        pts, cols = pts[keep], cols[keep]
    return pts, cols


def gravity_hint(recon: Reconstruction) -> np.ndarray:
    """Up direction from how people hold cameras: without roll, every camera's image x-axis is
    horizontal, so up is the direction most perpendicular to all of them. (Averaging the image-up
    vectors instead tilts toward the viewing direction when the camera looks down at a desk.)"""
    xs = recon.cam_to_world[:, :3, 0]
    _, sv, vt = np.linalg.svd(xs, full_matrices=False)
    up = vt[-1]
    mean_up = -recon.cam_to_world[:, :3, 1].mean(0)    # OpenCV y points down
    if np.dot(up, mean_up) < 0:
        up = -up
    # Degenerate when all x-axes are parallel (camera only translated): fall back to the mean.
    if sv[-2] < 0.2 * sv[0] or recon.n < 3:
        up = mean_up
    return up / np.linalg.norm(up)


def ransac_plane(pts: np.ndarray, up: np.ndarray, max_angle_deg: float, thresh: float, iters: int,
                 rng: np.random.Generator) -> Plane | None:
    if len(pts) < 50:
        return None
    best, best_n, best_d = None, None, None
    cos_max = np.cos(np.deg2rad(max_angle_deg))
    sample = pts if len(pts) < 60000 else pts[rng.choice(len(pts), 60000, replace=False)]
    for _ in range(iters):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-9:
            continue
        n /= norm
        if np.dot(n, up) < 0:
            n = -n
        if np.dot(n, up) < cos_max:
            continue
        d = np.dot(n, a)
        count = np.count_nonzero(np.abs(sample @ n - d) < thresh)
        if best is None or count > best:
            best, best_n, best_d = count, n, d
    if best_n is None:
        return None
    inl = np.flatnonzero(np.abs(pts @ best_n - best_d) < thresh)
    # Least-squares refit on inliers.
    q = pts[inl]
    centroid = q.mean(0)
    _, _, vt = np.linalg.svd(q - centroid, full_matrices=False)
    n = vt[-1] if np.dot(vt[-1], up) > 0 else -vt[-1]
    d = float(np.dot(n, centroid))
    inl = np.flatnonzero(np.abs(pts @ n - d) < thresh)
    return Plane(n, d, inl)


def horizontal_planes(pts: np.ndarray, up: np.ndarray, thresh: float, max_planes: int = 8,
                      min_frac: float = 0.005, seed: int = 0) -> list[Plane]:
    rng = np.random.default_rng(seed)
    remaining = np.arange(len(pts))
    planes = []
    for _ in range(max_planes):
        plane = ransac_plane(pts[remaining], up, 20.0, thresh, 400, rng)
        if plane is None or plane.count < min_frac * len(pts):
            break
        plane.inliers = remaining[plane.inliers]
        planes.append(plane)
        # Remove a band 3x wider than the inlier threshold: noisy depth makes a surface look like several
        # parallel slabs, which would otherwise use up every plane slot before the floor is found.
        band = np.abs(pts[remaining] @ plane.normal - plane.offset) < 3 * thresh
        remaining = remaining[~band]
    return planes


def largest_component_xy(pts: np.ndarray, cell: float) -> np.ndarray:
    """Indices of points in the largest 2D connected region (separates a table top from a shelf)."""
    from scipy.ndimage import binary_closing, label

    ij = np.floor((pts[:, :2] - pts[:, :2].min(0)) / cell).astype(int)
    grid = np.zeros(ij.max(0) + 1, bool)
    grid[ij[:, 0], ij[:, 1]] = True
    grid = binary_closing(grid, iterations=2)
    lab, n = label(grid)
    if n == 0:
        return np.arange(len(pts))
    sizes = np.bincount(lab.ravel())[1:]
    keep = np.argmax(sizes) + 1
    return np.flatnonzero(lab[ij[:, 0], ij[:, 1]] == keep)


def min_area_rect(xy: np.ndarray) -> dict:
    """Oriented rectangle: orientation from minAreaRect, extents from robust percentiles."""
    import cv2

    (_, _), (w, h), ang = cv2.minAreaRect(xy.astype(np.float32))
    yaw = np.deg2rad(ang)
    if h > w:
        yaw += np.pi / 2
    yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
    c, s = np.cos(yaw), np.sin(yaw)
    local = xy @ np.array([[c, -s], [s, c]])
    lo, hi = np.percentile(local, 0.5, axis=0), np.percentile(local, 99.5, axis=0)
    mid = (lo + hi) / 2
    center = np.array([[c, -s], [s, c]]) @ mid
    return {"center": [float(center[0]), float(center[1])], "size": [float(hi[0] - lo[0]), float(hi[1] - lo[1])],
            "yaw": float(yaw)}


def _classify(pts, planes, up, metric, extent, unit=None):
    R = rotation_between(up, np.array([0.0, 0, 1]))
    z = pts @ R.T[:, 2]
    heights = sorted(((float(np.median(z[p.inliers])), p) for p in planes), key=lambda h: h[0])
    lowest_h, lowest = heights[0]
    floor_seen = len(heights) > 1 and lowest.count > 0.02 * len(pts)
    # Floor and work surface must be at least ~0.3 m apart (in model units when the scale is known).
    gap = 0.3 * unit if unit else 0.2 * (1 if metric else extent / 1.5)
    above = [(h, p) for h, p in heights if h > lowest_h + gap]
    if not floor_seen or not above:
        # Everything is within one band (e.g. a table filmed from close up, split into slabs by depth
        # noise): no floor in view, and the best-supported plane is the work surface.
        return False, lowest, max(planes, key=lambda p: p.count), heights
    surface = max(above, key=lambda hp: hp[1].count)[1]
    return floor_seen, lowest, surface, heights


def align(recon: Reconstruction, table_height: float | None = None, known_scale: float | None = None,
          plane_thresh: float = 0.012) -> Alignment:
    notes = []
    pts, _ = sample_points(recon)
    up = gravity_hint(recon)

    # Scale-free threshold: relative to scene size if the model is not metric.
    extent = np.percentile(np.linalg.norm(pts - np.median(pts, 0), axis=1), 90)
    thresh = plane_thresh if recon.metric else plane_thresh * extent / 1.5

    planes = horizontal_planes(pts, up, thresh)
    if not planes:
        raise RuntimeError("no horizontal plane found: is the floor or a table visible?")
    # First pass picks floor and work surface with gravity from the best-supported plane.
    unit = (1.0 / known_scale) if known_scale else (1.0 if recon.metric else None)
    floor_seen, lowest, surface, heights = _classify(pts, planes, planes[0].normal, recon.metric, extent, unit)
    # Refine gravity from the work surface: it is closest to the cameras, so its depth is the most
    # accurate, and a small tilt fitted on a distant floor would lift one side of the table.
    if surface.count > 0.03 * len(pts):
        floor_seen, lowest, surface, heights = _classify(pts, planes, surface.normal, recon.metric, extent, unit)
        up = surface.normal
    else:
        up = planes[0].normal
    R = rotation_between(up, np.array([0.0, 0, 1]))
    pts_r = pts @ R.T
    surf_xy = pts_r[surface.inliers, :2].mean(0)
    surface_h = float(np.median(pts_r[surface.inliers, 2]))
    if floor_seen:
        # Depth noise grows with distance, so RANSAC can split one floor into several thin slabs.
        # Take every point near the floor estimate, away from the table footprint, and nearest the
        # cameras' working area, then use the median height.
        h0 = float(np.median(pts_r[lowest.inliers, 2]))
        band = np.abs(pts_r[:, 2] - h0) < 0.08 * (1 if recon.metric else extent / 1.5)
        dist = np.linalg.norm(pts_r[:, :2] - surf_xy, axis=1)
        f = pts_r[band & (dist > 0.3 * (1 if recon.metric else extent / 1.5))]
        d = np.linalg.norm(f[:, :2] - surf_xy, axis=1)
        f = f[d <= np.percentile(d, 40)]
        lowest_h = float(np.median(f[:, 2]))
    else:
        lowest_h = surface_h

    if known_scale is not None:
        scale = known_scale
        notes.append(f"scale from --scale {known_scale}")
    elif recon.metric and table_height is None:
        scale = 1.0
    elif table_height is not None and floor_seen:
        scale = table_height / (surface_h - lowest_h)
        notes.append(f"scale {scale:.4f} from table height {table_height} m")
    elif recon.metric:
        scale = 1.0
        notes.append("table height given but floor not seen: kept metric scale from the model")
    else:
        raise RuntimeError("reconstruction is not metric: pass --table-height (with the floor in view) "
                           "or --scale")

    if floor_seen and known_scale is not None and (surface_h - lowest_h) * scale < 0.55:
        # With an independent scale, a "floor" only ~0.3-0.5 m under a desk is chair seats or a
        # shelf, not the floor (dark carpet is often barely reconstructed).
        notes.append(f"lowest plane only {(surface_h - lowest_h) * scale:.2f} m below the surface at the "
                     f"measured scale: not the floor")
        floor_seen = False
    if floor_seen:
        floor_z = lowest_h * scale
    elif table_height is not None:
        floor_z = surface_h * scale - table_height
        notes.append("floor not seen: placed it table-height below the work surface")
    else:
        floor_z = float(np.percentile(pts_r[:, 2], 0.5)) * scale
        notes.append("floor not seen and no table height: floor at the lowest reconstructed points")

    # Footprint by region growing at the surface height, not just the tight RANSAC inliers: noisy
    # depth splits a table into slabs, and the inliers of one slab under-cover it.
    band = np.abs(pts_r[:, 2] - surface_h) * scale < 0.025
    surf_pts = pts_r[band] * scale
    if len(surf_pts) < surface.count:
        surf_pts = pts_r[surface.inliers] * scale
    surf_pts = surf_pts[largest_component_xy(surf_pts, 0.02)]
    rect = min_area_rect(surf_pts[:, :2])
    c, yaw = np.array(rect["center"]), rect["yaw"]
    Rz = np.array([[np.cos(-yaw), -np.sin(-yaw), 0], [np.sin(-yaw), np.cos(-yaw), 0], [0, 0, 1]])
    t = -Rz @ np.array([c[0], c[1], floor_z])
    T = homogeneous(Rz @ R, t)
    rect_aligned = {"center": [0.0, 0.0], "size": rect["size"], "yaw": 0.0,
                    "height": float(surface_h * scale - floor_z)}
    return Alignment(T, float(scale), bool(floor_seen), rect_aligned["height"], rect_aligned, notes)


def apply_alignment(recon: Reconstruction, al: Alignment) -> None:
    recon.apply_similarity(al.transform, al.scale)


def check_alignment(recon: Reconstruction) -> dict:
    pts, _ = sample_points(recon, per_view=5000)
    return {"z_p01": float(np.percentile(pts[:, 2], 1)), "z_p99": float(np.percentile(pts[:, 2], 99))}


__all__ = ["Alignment", "align", "apply_alignment", "sample_points", "transform_points"]

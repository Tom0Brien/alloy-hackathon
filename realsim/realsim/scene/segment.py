"""Split the fused reconstruction into a support surface, objects on it and static obstacles.

Geometry-first and class-agnostic: anything that sticks up from the work surface and is spatially
separate is an object. The agent later names objects, merges or splits clusters, and decides what is
dynamic, so this stage only has to avoid losing geometry.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh
from scipy import ndimage

from realsim.recon.align import min_area_rect


@dataclass
class Cluster:
    points: np.ndarray            # world-frame surface samples
    colors: np.ndarray
    rect: dict                    # footprint: center, size, yaw
    z_min: float
    z_max: float


@dataclass
class Segmentation:
    surface_height: float
    surface_rect: dict
    surface_thickness: float
    legs: list[dict]              # footprint rects of legs/pedestal under the surface
    objects: list[Cluster]
    obstacles: list[Cluster]
    notes: list[str] = field(default_factory=list)


def _components(points: np.ndarray, cell: float, dilate: int = 1, min_points: int = 50, dims: int = 3):
    lo = points[:, :dims].min(0)
    ijk = np.floor((points[:, :dims] - lo) / cell).astype(int)
    grid = np.zeros(ijk.max(0) + 1, bool)
    grid[tuple(ijk.T)] = True
    if dilate:
        grid = ndimage.binary_dilation(grid, iterations=dilate)
    lab, n = ndimage.label(grid, structure=np.ones((3,) * dims))
    point_lab = lab[tuple(ijk.T)]
    out = []
    for k in range(1, n + 1):
        idx = np.flatnonzero(point_lab == k)
        if len(idx) >= min_points:
            out.append(idx)
    return out


def _cluster(points, colors, idx) -> Cluster:
    p = points[idx]
    return Cluster(p, colors[idx], min_area_rect(p[:, :2]), float(np.percentile(p[:, 2], 0.5)),
                   float(np.percentile(p[:, 2], 99.5)))


def _in_rect(xy: np.ndarray, rect: dict, margin: float = 0.0) -> np.ndarray:
    c, s = np.cos(rect["yaw"]), np.sin(rect["yaw"])
    d = xy - np.array(rect["center"])
    local = d @ np.array([[c, -s], [s, c]])
    return (np.abs(local[:, 0]) <= rect["size"][0] / 2 + margin) & (np.abs(local[:, 1]) <= rect["size"][1] / 2 + margin)


def segment(work_mesh: trimesh.Trimesh, room_mesh: trimesh.Trimesh, surface_rect: dict, surface_height: float,
            min_object_height: float = 0.012, max_object_height: float = 0.5,
            seed_height: float = 0.012) -> Segmentation:
    notes = []
    # Dense surface samples carry colour and are evenly spread (vertices bunch up at creases).
    wp, wf = trimesh.sample.sample_surface_even(work_mesh, min(400_000, len(work_mesh.faces) * 2), seed=0)
    wc = _sample_colors(work_mesh, wf, wp)
    normals = work_mesh.face_normals[wf]

    # Refine the surface height on upward-facing samples inside the footprint.
    on_top = _in_rect(wp[:, :2], surface_rect, -0.03) & (normals[:, 2] > 0.95) & \
        (np.abs(wp[:, 2] - surface_height) < 0.03)
    if on_top.sum() > 200:
        surface_height = float(np.median(wp[on_top, 2]))
        top_rect = min_area_rect(wp[on_top | (_in_rect(wp[:, :2], surface_rect, 0.02) &
                                              (np.abs(wp[:, 2] - surface_height) < 0.006)), :2])
        if abs(top_rect["yaw"]) < 0.2:
            surface_rect = top_rect

    # Height above a locally fitted plane: a few millimetres of tilt or TSDF bulge across a 1 m table
    # would otherwise bridge separate objects.
    plane = _fit_plane(wp[on_top]) if on_top.sum() > 200 else np.array([0.0, 0.0, surface_height])
    rel = wp[:, 2] - (wp[:, 0] * plane[0] + wp[:, 1] * plane[1] + plane[2])
    footprint = _in_rect(wp[:, :2], surface_rect, 0.02)
    seed = footprint & (rel > seed_height) & (rel < max_object_height)
    low = footprint & (rel > 0.004) & (rel <= seed_height)
    objects = []
    if seed.any():
        from scipy.spatial import cKDTree

        pts, cols = wp[seed], wc[seed]
        groups = _components(pts, 0.008, dilate=1, min_points=150)
        label = np.full(len(pts), -1)
        for g, idx in enumerate(groups):
            label[idx] = g
        # Grow each object down to the table with low points that touch it (thin objects, bevels).
        if low.any() and groups:
            kept = label >= 0
            dist, nn = cKDTree(pts[kept][:, :2]).query(wp[low][:, :2], distance_upper_bound=0.008)
            ok = np.isfinite(dist)
            pts = np.concatenate([pts[kept], wp[low][ok]])
            cols = np.concatenate([cols[kept], wc[low][ok]])
            label = np.concatenate([label[kept], label[kept][nn[ok]]])
        # Merge clusters whose surfaces come within 1.5 cm: open structures (LEGO, wire racks, chair
        # backs) leave gaps wider than the voxel grid. Touching-but-separate objects can be split again
        # by the agent; an object in five pieces cannot be grasped.
        label = _merge_close(pts, label, len(groups), 0.015)
        for g in np.unique(label[label >= 0]):
            c = _cluster(pts, cols, np.flatnonzero(label == g))
            if c.z_max - surface_height < min_object_height or max(c.rect["size"]) < 0.015:
                continue
            objects.append(c)
    objects.sort(key=lambda c: (c.rect["center"][0], c.rect["center"][1]))

    # Room-scale geometry: legs under the surface, and obstacles elsewhere.
    rp, rf = trimesh.sample.sample_surface_even(room_mesh, min(400_000, len(room_mesh.faces) * 2), seed=1)
    rc = _sample_colors(room_mesh, rf, rp)
    # Vertical structure seen as a 2D occupancy of points between 10 cm and just under the top
    # (floor noise and the tabletop itself excluded), then split into boxes.
    band = (rp[:, 2] > 0.1)
    # Stop well below the top so the slab's underside does not join the legs into one blob.
    under = _in_rect(rp[:, :2], surface_rect, -0.005) & band & (rp[:, 2] < 0.8 * surface_height)
    legs = []
    if under.sum() > 30:
        q = rp[under]
        for idx in _components(q, 0.02, dilate=0, min_points=20, dims=2):
            if np.ptp(q[idx, 2]) > 0.3 * surface_height:  # tall enough to be a leg, not a dropped item
                legs += [r for r, _ in box_split(q[idx], 0.02)]
    if not legs:
        notes.append("no legs seen under the work surface; support modelled as a solid block")

    thickness = 0.03
    side = _in_rect(rp[:, :2], surface_rect, 0.015) & ~_in_rect(rp[:, :2], surface_rect, -0.015) & \
        (rp[:, 2] < surface_height) & (rp[:, 2] > surface_height - 0.12)
    if side.sum() > 50:
        thickness = float(np.clip(surface_height - np.percentile(rp[side, 2], 5), 0.015, 0.1))

    # Obstacles: vertical structure away from the work surface. Points at the work surface's own height
    # are excluded: they are the table continuing beyond its detected footprint, not something to avoid.
    elsewhere = band & ~_in_rect(rp[:, :2], surface_rect, 0.05) & (np.abs(rp[:, 2] - surface_height) > 0.04)
    obstacles = []
    if elsewhere.sum() > 100:
        for rect, idx in grid_cover(rp[elsewhere], 0.1, min_points=25):
            q = rp[elsewhere][idx]
            obstacles.append(Cluster(q, rc[elsewhere][idx], rect, 0.0, float(np.percentile(q[:, 2], 98))))
    return Segmentation(surface_height, surface_rect, thickness, legs, objects, obstacles, notes)


def _merge_close(points: np.ndarray, label: np.ndarray, n: int, dist: float) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    if n < 2:
        return label
    trees = [cKDTree(points[label == g]) for g in range(n)]
    edges = []
    for a in range(n):
        for b in range(a + 1, n):
            if trees[a].n and trees[b].n and trees[a].query(points[label == b], distance_upper_bound=dist)[0].min() < dist:
                edges.append((a, b))
    if not edges:
        return label
    e = np.array(edges)
    _, comp = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)
    out = label.copy()
    out[label >= 0] = comp[label[label >= 0]]
    return out


def grid_cover(points: np.ndarray, cell: float, min_points: int = 20):
    """Exact rectangle cover of a 2D occupancy grid: runs of occupied cells along x, merged with
    identical runs in the next row. Unlike one box per cluster, it never covers empty floor, so an
    obstacle box can't swallow the table next to it. Yields (rect, point indices)."""
    lo = points[:, :2].min(0)
    ij = np.floor((points[:, :2] - lo) / cell).astype(int)
    shape = ij.max(0) + 1
    count = np.zeros(shape, int)
    np.add.at(count, (ij[:, 0], ij[:, 1]), 1)
    occ = count >= max(3, min_points // 8)
    rects, open_runs = [], {}
    for y in range(shape[1] + 1):
        runs = set()
        if y < shape[1]:
            col = occ[:, y]
            x = 0
            while x < shape[0]:
                if col[x]:
                    x0 = x
                    while x < shape[0] and col[x]:
                        x += 1
                    runs.add((x0, x))
                else:
                    x += 1
        for run in list(open_runs):
            if run not in runs:
                rects.append((run[0], run[1], open_runs.pop(run), y))
        for run in runs:
            open_runs.setdefault(run, y)
    out = []
    for x0, x1, y0, y1 in rects:
        sel = np.flatnonzero((ij[:, 0] >= x0) & (ij[:, 0] < x1) & (ij[:, 1] >= y0) & (ij[:, 1] < y1))
        if len(sel) < min_points:
            continue
        center = lo + (np.array([x0 + x1, y0 + y1]) / 2) * cell
        out.append(({"center": center.tolist(), "size": [(x1 - x0) * cell, (y1 - y0) * cell], "yaw": 0.0}, sel))
    return out


def box_split(points: np.ndarray, cell: float, min_fill: float = 0.55, depth: int = 0):
    """Cover a 2D footprint with oriented rectangles: split along the long axis until each piece
    fills its rectangle well. Keeps an L-shaped pair of walls from becoming one room-sized box."""
    rect = min_area_rect(points[:, :2])
    ij = np.floor((points[:, :2] - points[:, :2].min(0)) / cell).astype(int)
    occupied = len(np.unique(ij, axis=0)) * cell * cell
    area = max(rect["size"][0], cell) * max(rect["size"][1], cell)
    if occupied / area >= min_fill or len(points) < 40 or depth > 6:
        return [(rect, np.arange(len(points)))]
    c, s = np.cos(rect["yaw"]), np.sin(rect["yaw"])
    along = (points[:, :2] - rect["center"]) @ np.array([c, s])
    out = []
    for half in (along < 0, along >= 0):
        idx = np.flatnonzero(half)
        if len(idx) == 0:
            continue
        for comp in _components(points[idx], cell, dilate=0, min_points=10, dims=2):
            for r, sub in box_split(points[idx][comp], cell, min_fill, depth + 1):
                out.append((r, idx[comp][sub]))
    return out


def _fit_plane(p: np.ndarray) -> np.ndarray:
    """Robust z = a x + b y + c."""
    A = np.column_stack([p[:, 0], p[:, 1], np.ones(len(p))])
    keep = np.ones(len(p), bool)
    for _ in range(3):
        coef, *_ = np.linalg.lstsq(A[keep], p[keep, 2], rcond=None)
        r = np.abs(A @ coef - p[:, 2])
        keep = r < max(0.002, 2.5 * np.median(r[keep]))
    return coef


def _sample_colors(mesh: trimesh.Trimesh, faces: np.ndarray, pts: np.ndarray) -> np.ndarray:
    vc = getattr(mesh.visual, "vertex_colors", None)
    if vc is None or len(vc) != len(mesh.vertices):
        return np.full((len(pts), 3), 128, np.uint8)
    tri = mesh.faces[faces]
    bary = trimesh.triangles.points_to_barycentric(mesh.vertices[tri], pts)
    col = np.einsum("ij,ijk->ik", np.clip(bary, 0, 1), vc[tri][:, :, :3].astype(float))
    return np.clip(col, 0, 255).astype(np.uint8)

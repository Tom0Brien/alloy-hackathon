"""Turn an object's observed surface points into a closed mesh, a collision model and a mass.

A phone sees objects on a table from above and around, never from below. So we model each object as
a 2.5D solid: per footprint cell, solid from the support surface up to the highest observed point.
That closes the unseen bottom correctly and keeps concavities that open upward (bowls, mug mouths).
Collision is then a primitive when one fits well (fast and stable for grasping), a convex hull when
the solid is nearly convex, or a CoACD convex decomposition otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh
from scipy import ndimage

from realsim.geometry import yaw_quat
from realsim.scene.segment import Cluster
from realsim.scene.spec import Geom


@dataclass
class ObjectModel:
    pos: np.ndarray        # body origin (world): footprint centre at mid-height
    yaw: float
    mesh_local: trimesh.Trimesh
    primitive: Geom | None
    primitive_iou: float
    solidity: float
    volume: float
    height: float


def heightfield_solid(points_local: np.ndarray, base_z: float, cell: float = 0.004):
    """points in body-aligned frame (x, y footprint; z absolute). Returns watertight mesh and the mask."""
    from skimage.measure import marching_cubes

    lo = points_local[:, :2].min(0) - 2 * cell
    hi = points_local[:, :2].max(0) + 2 * cell
    n = np.ceil((hi - lo) / cell).astype(int) + 1
    ij = np.floor((points_local[:, :2] - lo) / cell).astype(int)
    hmap = np.full(n, -np.inf)
    np.maximum.at(hmap, (ij[:, 0], ij[:, 1]), points_local[:, 2])
    count = np.zeros(n)
    np.add.at(count, (ij[:, 0], ij[:, 1]), 1)
    # Sparse fringe cells come from depth noise at silhouettes; keep cells with real support.
    density = ndimage.uniform_filter(count, size=3)
    occupied = density[count > 0]
    mask = density >= 0.25 * np.median(occupied) if len(occupied) else count > 0
    core = mask & (count > 0)                      # observed, well-supported cells (for shape tests)
    hmap[~mask] = -np.inf
    mask = ndimage.binary_closing(mask, iterations=2)
    mask = ndimage.binary_fill_holes(mask)
    mask = ndimage.binary_opening(mask, iterations=1)
    # Fill gaps in the height map from neighbours, then take a robust local max.
    filled = np.where(np.isfinite(hmap), hmap, -np.inf)
    for _ in range(4):
        grown = ndimage.maximum_filter(filled, size=3)
        filled = np.where(np.isfinite(filled), filled, grown)
    filled = np.where(np.isfinite(filled), filled, base_z)
    filled = ndimage.median_filter(filled, size=3)
    top = float(np.percentile(filled[mask], 99)) if mask.any() else base_z
    nz = max(2, int(np.ceil((top - base_z) / cell)) + 2)
    zc = base_z + (np.arange(nz) - 0.5) * cell
    vol = (zc[None, None, :] <= filled[:, :, None]) & mask[:, :, None] & (zc[None, None, :] >= base_z)
    padded = np.pad(vol, 1)
    verts, faces, _, _ = marching_cubes(padded.astype(np.float32), 0.5)
    verts = (verts - 1) * cell
    verts[:, 0] += lo[0] + cell / 2
    verts[:, 1] += lo[1] + cell / 2
    verts[:, 2] += zc[0]
    mesh = trimesh.Trimesh(verts, faces, process=True)
    trimesh.smoothing.filter_taubin(mesh, iterations=6)
    if mesh.volume < 0:
        mesh.invert()
    return mesh, core, lo, cell


def model_object(cluster: Cluster, support_height: float) -> ObjectModel:
    yaw = cluster.rect["yaw"]
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    center_xy = np.array(cluster.rect["center"])
    local = cluster.points.copy()
    local[:, :2] = (local[:, :2] - center_xy) @ R          # world -> footprint-aligned
    solid, mask, lo, cell = heightfield_solid(local, support_height)
    height = float(solid.bounds[1, 2] - support_height)
    mid_z = support_height + height / 2
    solid.apply_translation([0, 0, -mid_z])                # body frame: origin at the box centre
    hull = solid.convex_hull
    solidity = float(solid.volume / hull.volume) if hull.volume > 0 else 1.0

    # Primitive candidates: equal-area circle and rectangle, scored by IoU with the observed footprint.

    xs, ys = np.nonzero(mask)
    fx = lo[0] + (xs + 0.5) * cell
    fy = lo[1] + (ys + 0.5) * cell
    footprint = np.column_stack([fx, fy]).astype(np.float32)
    area = mask.sum() * cell * cell
    gx = lo[0] + (np.arange(mask.shape[0]) + 0.5) * cell
    gy = lo[1] + (np.arange(mask.shape[1]) + 0.5) * cell
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    ccx, ccy = fx.mean(), fy.mean()
    r = np.sqrt(area / np.pi)
    circle = (GX - ccx) ** 2 + (GY - ccy) ** 2 <= r * r
    # The body frame is already aligned with the footprint's minimum-area rectangle.
    plo, phi = np.percentile(footprint, 1, axis=0), np.percentile(footprint, 99, axis=0)
    rcx, rcy = (plo + phi) / 2
    aspect = max(phi[0] - plo[0], cell) / max(phi[1] - plo[1], cell)
    rw = np.sqrt(area * aspect)
    rh = area / rw
    rect = (np.abs(GX - rcx) <= rw / 2) & (np.abs(GY - rcy) <= rh / 2)
    def iou(a, b):
        return float((a & b).sum() / max((a | b).sum(), 1))

    circ_iou, rect_iou = iou(circle, mask), iou(rect, mask)
    tops = local[:, 2] - support_height
    flat_top = np.std(tops[tops > 0.85 * height]) < 0.06 * height if height > 0 else True
    primitive, fill = None, max(rect_iou, circ_iou)
    if flat_top and solidity > 0.8 and fill > 0.78:
        if circ_iou > rect_iou + 0.02 and 0.8 < aspect < 1.25:
            radial = np.hypot(fx - ccx, fy - ccy)
            radius = max(r, float(np.percentile(radial, 95)) + cell / 2)
            primitive = Geom(type="cylinder", size=[radius, height / 2], pos=[ccx, ccy, 0])
        else:
            half = (phi - plo) / 2 + cell / 2
            primitive = Geom(type="box", size=[half[0], half[1], height / 2], pos=[rcx, rcy, 0])

    pos = np.array([center_xy[0], center_xy[1], mid_z])
    return ObjectModel(pos, yaw, solid, primitive, float(fill), solidity, float(solid.volume), height)


def collision_geoms(model: ObjectModel, out_dir, stem: str, use_coacd: bool = True) -> tuple[list[Geom], str]:
    """Pick the collision representation; writes convex-part meshes when needed."""
    from pathlib import Path

    out_dir = Path(out_dir)
    if model.primitive is not None:
        return [model.primitive], f"primitive {model.primitive.type} (footprint IoU {model.primitive_iou:.2f})"
    if model.solidity > 0.8 or not use_coacd:
        path = out_dir / f"{stem}_hull.obj"
        model.mesh_local.convex_hull.export(path)
        return [_mesh_geom(model.mesh_local.convex_hull, path)], f"convex hull (solidity {model.solidity:.2f})"
    try:
        import coacd

        parts = coacd.run_coacd(coacd.Mesh(model.mesh_local.vertices, model.mesh_local.faces),
                                threshold=0.06, max_convex_hull=8, preprocess_mode="auto")
    except Exception as exc:                               # coacd missing or failed: fall back to hull
        path = out_dir / f"{stem}_hull.obj"
        model.mesh_local.convex_hull.export(path)
        return [_mesh_geom(model.mesh_local.convex_hull, path)], f"convex hull (CoACD unavailable: {exc})"
    geoms = []
    for k, (v, f) in enumerate(parts):
        path = out_dir / f"{stem}_part{k}.obj"
        part = trimesh.Trimesh(v, f)
        part.export(path)
        geoms.append(_mesh_geom(part, path))
    return geoms, f"CoACD {len(geoms)} convex parts (solidity {model.solidity:.2f})"


def _mesh_geom(mesh: trimesh.Trimesh, path) -> Geom:
    """Mesh geoms are written in the body frame (pos 0); `size` records half extents for mass and
    reach estimates (MuJoCo ignores size for meshes)."""
    lo, hi = mesh.bounds
    return Geom(type="mesh", mesh=f"assets/{path.name}", size=((hi - lo) / 2).tolist(),
                pos=[0.0, 0.0, 0.0])


def default_mass(volume: float, density: float = 250.0) -> float:
    """Household objects average well below solid density (hollow boxes, cans)."""
    return float(np.clip(volume * density, 0.02, 5.0))


def body_quat(yaw: float) -> list[float]:
    return yaw_quat(yaw).tolist()

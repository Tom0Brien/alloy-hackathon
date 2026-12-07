"""Stage 1 runner: keyframes -> aligned reconstruction, point cloud and TSDF meshes."""

from __future__ import annotations

import numpy as np

from realsim.geometry import write_ply
from realsim.project import Run, write_json
from realsim.recon.align import align, apply_alignment, sample_points
from realsim.recon.base import Reconstruction, get_backend
from realsim.recon.tsdf import TSDFVolume


def reconstruct(run: Run, backend: str = "mapanything", table_height: float | None = None,
                scale: float | None = None, **backend_kwargs) -> Reconstruction:
    if backend == "photogrammetry":
        from realsim.recon.photogrammetry import reconstruct_photogrammetry
        reconstruct_photogrammetry(run, table_height=table_height, scale=scale, **backend_kwargs)
        return Reconstruction.load(run.recon_npz)
    frames = sorted(run.frames.glob("*.jpg"))
    if not frames:
        raise FileNotFoundError(f"no keyframes in {run.frames}; run `realsim frames` first")
    recon = get_backend(backend, **backend_kwargs).reconstruct(frames)
    al = align(recon, table_height=table_height, known_scale=scale)
    apply_alignment(recon, al)
    recon.save(run.recon_npz)
    write_json(run.recon / "alignment.json", al.to_json())
    fuse(run, recon)
    return recon


def confidence_weights(recon: Reconstruction, i: int) -> np.ndarray:
    """Per-pixel TSDF weight in [0, 1]: confidence relative to the frame's confident pixels.

    Relative to a high percentile rather than min-max, so it degrades gracefully when a backend's
    confidence takes few distinct values (or is constant)."""
    c = recon.conf[i]
    valid = recon.depth[i] > 0
    if not valid.any():
        return np.zeros_like(c)
    ref = np.percentile(c[valid], 90)
    if ref <= 0:
        return valid.astype(np.float32)
    return (np.clip(c / ref, 0.0, 1.0) * valid).astype(np.float32)


def fuse(run: Run, recon: Reconstruction, room_radius: float = 3.5, coarse_voxel: float = 0.02,
         fine_voxel: float = 0.005) -> dict:
    from realsim.project import read_json

    al = read_json(run.recon / "alignment.json")
    rect = al["work_surface_rect"]
    top = al["work_surface_height"]

    pts, cols = sample_points(recon, per_view=40000)
    near = np.linalg.norm(pts[:, :2], axis=1) < room_radius
    pts, cols = pts[near], cols[near]
    pts, cols = voxel_downsample(pts, cols, 0.004)
    write_ply(run.recon / "points.ply", pts, cols)

    # Coarse room-scale volume for the static background; fine volume around the work surface for objects.
    hi_z = min(float(np.percentile(pts[:, 2], 99.5)) + 0.05, 2.8)
    coarse = TSDFVolume.from_bounds([-room_radius, -room_radius, -0.05], [room_radius, room_radius, hi_z],
                                    coarse_voxel)
    sx, sy = rect["size"]
    margin = 0.12
    fine = TSDFVolume.from_bounds([-sx / 2 - margin, -sy / 2 - margin, top - 0.06],
                                  [sx / 2 + margin, sy / 2 + margin, top + 0.55], fine_voxel)
    for i in range(recon.n):
        w = confidence_weights(recon, i)
        depth = np.where(w > 0.05, recon.depth[i], 0)
        coarse.integrate(depth, recon.K[i], recon.cam_to_world[i], recon.images[i], w)
        fine.integrate(depth, recon.K[i], recon.cam_to_world[i], recon.images[i], w)

    coarse_mesh = coarse.extract_mesh(min_weight=0.25)
    fine_mesh = fine.extract_mesh(min_weight=0.5)
    coarse_mesh.export(run.recon / "mesh_room.ply")
    fine_mesh.export(run.recon / "mesh_work.ply")
    np.savez_compressed(run.recon / "tsdf_work.npz", tsdf=fine.tsdf.astype(np.float16),
                        weight=fine.weight.astype(np.float16), origin=fine.origin, voxel=fine.voxel)
    stats = {"points": len(pts), "room_mesh_faces": len(coarse_mesh.faces),
             "work_mesh_faces": len(fine_mesh.faces), "coarse_voxel": coarse.voxel, "fine_voxel": fine.voxel}
    write_json(run.recon / "fusion.json", stats)
    return stats


def voxel_downsample(pts: np.ndarray, cols: np.ndarray, voxel: float):
    keys = np.floor(pts / voxel).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    out_p = np.zeros((len(counts), 3))
    out_c = np.zeros((len(counts), 3))
    np.add.at(out_p, inv, pts)
    np.add.at(out_c, inv, cols.astype(float))
    return out_p / counts[:, None], (out_c / counts[:, None]).astype(np.uint8)

"""Truncated signed distance fusion of posed depth maps (Curless & Levoy style), numpy only.

Feed-forward depth is per-view and slightly inconsistent; averaging it in a TSDF gives one clean
surface with colour, which is what meshing, segmentation and texture baking need.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TSDFVolume:
    origin: np.ndarray       # world position of voxel (0, 0, 0) centre
    voxel: float
    dims: tuple[int, int, int]

    def __post_init__(self):
        self.origin = np.asarray(self.origin, np.float64)
        self.trunc = 4.0 * self.voxel
        self.tsdf = np.ones(self.dims, np.float32)
        self.weight = np.zeros(self.dims, np.float32)
        self.color = np.zeros(self.dims + (3,), np.float32)

    @classmethod
    def from_bounds(cls, lo, hi, voxel: float, max_voxels: int = 25_000_000) -> "TSDFVolume":
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        dims = np.ceil((hi - lo) / voxel).astype(int)
        while np.prod(dims) > max_voxels:
            voxel *= 1.15
            dims = np.ceil((hi - lo) / voxel).astype(int)
        return cls(lo + voxel / 2, voxel, tuple(int(d) for d in dims))

    def integrate(self, depth: np.ndarray, K: np.ndarray, cam_to_world: np.ndarray, rgb: np.ndarray,
                  weight: np.ndarray | None = None, max_depth: float = 6.0) -> None:
        H, W = depth.shape
        w2c = np.linalg.inv(cam_to_world)
        R, t = w2c[:3, :3], w2c[:3, 3]
        nx, ny, nz = self.dims
        ys, zs = np.meshgrid(np.arange(ny), np.arange(nz), indexing="ij")
        yz = np.stack([ys.ravel(), zs.ravel()], 1) * self.voxel + self.origin[1:]
        for ix in range(nx):
            x = self.origin[0] + ix * self.voxel
            p = np.column_stack([np.full(len(yz), x), yz])
            pc = p @ R.T + t
            z = pc[:, 2]
            front = z > 0.05
            u = np.full(len(z), -1, np.int64)
            v = np.full(len(z), -1, np.int64)
            u[front] = np.floor(pc[front, 0] / z[front] * K[0, 0] + K[0, 2]).astype(np.int64)
            v[front] = np.floor(pc[front, 1] / z[front] * K[1, 1] + K[1, 2]).astype(np.int64)
            inside = front & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            if not inside.any():
                continue
            idx = np.flatnonzero(inside)
            d = depth[v[idx], u[idx]]
            ok = (d > 0) & (d < max_depth)
            idx, d = idx[ok], d[ok]
            sdf = d - z[idx]
            ok = sdf > -self.trunc
            idx, sdf = idx[ok], sdf[ok]
            if len(idx) == 0:
                continue
            obs = np.clip(sdf / self.trunc, -1, 1).astype(np.float32)
            w_obs = np.ones(len(idx), np.float32) if weight is None else weight[v[idx], u[idx]].astype(np.float32)
            iy, iz = idx // nz, idx % nz
            w_old = self.weight[ix, iy, iz]
            w_new = w_old + w_obs
            self.tsdf[ix, iy, iz] = (self.tsdf[ix, iy, iz] * w_old + obs * w_obs) / w_new
            self.weight[ix, iy, iz] = w_new
            near = np.abs(sdf) < self.trunc
            c = rgb[v[idx[near]], u[idx[near]]].astype(np.float32)
            iyn, izn = iy[near], iz[near]
            wo, wn = w_old[near][:, None], w_new[near][:, None]
            self.color[ix, iyn, izn] = (self.color[ix, iyn, izn] * wo + c * w_obs[near][:, None]) / wn

    def extract_mesh(self, min_weight: float = 1.0):
        """Marching cubes -> trimesh.Trimesh with vertex colours, in world coordinates."""
        import trimesh
        from skimage.measure import marching_cubes

        observed = self.weight >= min_weight
        if not observed.any():
            return trimesh.Trimesh()
        verts, faces, normals, _ = marching_cubes(self.tsdf, level=0.0, mask=observed,
                                                  allow_degenerate=False)
        idx = np.clip(np.round(verts).astype(int), 0, np.array(self.dims) - 1)
        colors = self.color[idx[:, 0], idx[:, 1], idx[:, 2]]
        world = verts * self.voxel + self.origin
        mesh = trimesh.Trimesh(world, faces, vertex_colors=np.clip(colors, 0, 255).astype(np.uint8),
                               process=False)
        mesh.remove_unreferenced_vertices()
        return mesh

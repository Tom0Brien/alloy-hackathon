"""Photographic room backdrop: proxy planes (floor, walls, ceiling) textured from the capture.

Multi-view stereo recovers the desk in detail but fails on what surrounds it: white walls, carpet and
windows have no texture to match, and people walk through the shot. Leaving that empty (a grey void
around a detailed desk) is what makes a reconstruction look like a reconstruction.

The fix is the classic image-based-rendering proxy: fit the room's planes (floor at z=0, four walls
from where the dense points stop, a ceiling) and texture each texel with the per-channel median of
every frame that sees it unoccluded by the reconstructed mesh (its rendered depth is the z-test).
The median over ~100 views removes people and specular glints; the planes give correct parallax for
the floor and approximately correct parallax for the walls as the robot's camera moves.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from realsim.recon.base import Reconstruction


@dataclass
class Plane:
    name: str
    origin: np.ndarray      # corner (world)
    u: np.ndarray           # edge vector along texture u (world, full length)
    v: np.ndarray           # edge vector along texture v (world, full length)

    @property
    def normal(self) -> np.ndarray:
        n = np.cross(self.u, self.v)
        return n / np.linalg.norm(n)


def fit_room(points: np.ndarray, cam_pos: np.ndarray, table_rect: dict | None, yaw: float | None = None,
             height: float | None = None) -> tuple[list[Plane], dict]:
    """Room box in the table's frame. Walls sit where the dense points above desk height end (the
    98th percentile per side), but always beyond every camera; height from the highest points."""
    yaw = float(table_rect["yaw"]) if (yaw is None and table_rect) else float(yaw or 0.0)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])            # room frame -> world (xy)
    centre = np.asarray(table_rect["center"], float) if table_rect else np.zeros(2)
    local = (points[:, :2] - centre) @ R
    cam_local = (cam_pos[:, :2] - centre) @ R
    high = (points[:, 2] > 0.9) & (points[:, 2] < 2.6)
    bounds = {}
    for axis, name in ((0, "x"), (1, "y")):
        for sign, side in ((-1, "min"), (1, "max")):
            q = local[high, axis] * sign
            cam = float((cam_local[:, axis] * sign).max()) + 0.6
            wall = float(np.percentile(q, 98)) if len(q) > 200 else cam + 1.5
            bounds[f"{name}{side}"] = sign * max(wall, cam, 1.5)
    top = height or float(np.clip(np.percentile(points[points[:, 2] > 0.5, 2], 99.5) + 0.3, 2.9, 3.5))
    x0, x1, y0, y1 = bounds["xmin"], bounds["xmax"], bounds["ymin"], bounds["ymax"]

    def w(x, y, z):
        xy = centre + R @ np.array([x, y])
        return np.array([xy[0], xy[1], z])

    def edge(a, b):
        return b - a

    planes = [
        Plane("floor", w(x0, y0, 0), edge(w(x0, y0, 0), w(x1, y0, 0)), edge(w(x0, y0, 0), w(x0, y1, 0))),
        Plane("ceiling", w(x0, y1, top), edge(w(x0, y1, top), w(x1, y1, top)), edge(w(x0, y1, top), w(x0, y0, top))),
        Plane("wall_ymin", w(x0, y0, top), edge(w(x0, y0, top), w(x1, y0, top)), edge(w(x0, y0, top), w(x0, y0, 0))),
        Plane("wall_xmax", w(x1, y0, top), edge(w(x1, y0, top), w(x1, y1, top)), edge(w(x1, y0, top), w(x1, y0, 0))),
        Plane("wall_ymax", w(x1, y1, top), edge(w(x1, y1, top), w(x0, y1, top)), edge(w(x1, y1, top), w(x1, y1, 0))),
        Plane("wall_xmin", w(x0, y1, top), edge(w(x0, y1, top), w(x0, y0, top)), edge(w(x0, y1, top), w(x0, y1, 0))),
    ]
    # Every plane's normal should face the room centre.
    mid = w(0.5 * (x0 + x1), 0.5 * (y0 + y1), top / 2)
    for p in planes:
        if np.dot(p.normal, mid - (p.origin + 0.5 * (p.u + p.v))) < 0:
            p.origin, p.u = p.origin + p.u, -p.u
    info = {"yaw": yaw, "centre": centre.tolist(), "bounds": bounds, "height": top}
    return planes, info


def median_colours(recon: Reconstruction, X: np.ndarray, normals: np.ndarray, chunk: int = 60_000,
                   occlusion_margin: float = 0.12, min_cos: float = 0.12,
                   occlusion_rel: float = 0.03, exclude: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-point median colour over the frames that see the point unoccluded (the reconstruction's
    rendered depth is the z-test) and not too obliquely. Returns (colours Nx3 uint8, covered N bool)."""
    N = recon.n
    hh, ww = recon.hw
    w2c = np.stack([np.linalg.inv(T) for T in recon.cam_to_world])
    cam_pos = recon.cam_to_world[:, :3, 3]
    normals = np.broadcast_to(normals, X.shape)
    out = np.zeros((len(X), 3), np.uint8)
    cov = np.zeros(len(X), bool)
    for s in range(0, len(X), chunk):
        P = X[s:s + chunk]
        n = normals[s:s + chunk]
        samples = np.full((len(P), N, 3), np.nan, np.float32)
        weight = np.zeros((len(P), N), np.float32)
        for i in range(N):
            ray = cam_pos[i] - P
            dist = np.linalg.norm(ray, axis=1)
            cosang = np.einsum("ij,ij->i", ray, n) / np.maximum(dist, 1e-6)
            Pc = P @ w2c[i, :3, :3].T + w2c[i, :3, 3]
            z = Pc[:, 2]
            ok = (z > 0.1) & (cosang > min_cos)
            uv = Pc[:, :2] / np.maximum(z, 1e-6)[:, None] * [recon.K[i, 0, 0], recon.K[i, 1, 1]] + recon.K[i, :2, 2]
            u, v = uv[:, 0], uv[:, 1]
            ok &= (u >= 0) & (u < ww - 1) & (v >= 0) & (v < hh - 1)
            idx = np.flatnonzero(ok)
            if len(idx) == 0:
                continue
            ui, vi = u[idx].astype(int), v[idx].astype(int)
            d = recon.depth[i, vi, ui]
            vis = (d <= 0) | (d > z[idx] - occlusion_margin - occlusion_rel * z[idx])
            if exclude is not None and i in exclude:
                vis &= ~exclude[i][vi, ui]
            idx, ui, vi = idx[vis], ui[vis], vi[vis]
            samples[idx, i] = recon.images[i, vi, ui]
            weight[idx, i] = cosang[idx] / np.maximum(dist[idx], 0.3)
        have = np.isfinite(samples[:, :, 0])
        cnt = have.sum(1)
        # Keep the better-resolved half of the views (closer / more frontal), then take the median:
        # robust to people, glare and slight misregistration.
        thr = np.nanmedian(np.where(have, weight, np.nan), axis=1, keepdims=True) if cnt.any() else 0
        sel = have & ((weight >= np.nan_to_num(thr)) | (cnt[:, None] < 4))
        med = np.nanmedian(np.where(sel[:, :, None], samples, np.nan), axis=1)
        good = cnt >= 2
        out[s:s + chunk][good] = np.clip(med[good], 0, 255).astype(np.uint8)
        cov[s:s + chunk] = good
    return out, cov


def photo_consistency(recon: Reconstruction, X: np.ndarray, normals: np.ndarray, frames=None,
                      occlusion_margin: float = 0.04) -> float:
    """Mean per-point colour spread (MAD over views) of a hypothesised surface: low when the surface
    is where the real one is, because then every camera sees the same paint at that point."""
    hh, ww = recon.hw
    frames = range(recon.n) if frames is None else frames
    cols = []
    for i in frames:
        w2c = np.linalg.inv(recon.cam_to_world[i])
        ray = recon.cam_to_world[i][:3, 3] - X
        cosang = np.einsum("ij,ij->i", ray, normals) / np.linalg.norm(ray, axis=1)
        Pc = X @ w2c[:3, :3].T + w2c[:3, 3]
        z = Pc[:, 2]
        uv = Pc[:, :2] / np.maximum(z, 1e-6)[:, None] * [recon.K[i, 0, 0], recon.K[i, 1, 1]] + recon.K[i, :2, 2]
        ok = (z > 0.1) & (cosang > 0.3) & (uv[:, 0] >= 0) & (uv[:, 0] < ww - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < hh - 1)
        c = np.full((len(X), 3), np.nan, np.float32)
        idx = np.flatnonzero(ok)
        ui, vi = uv[idx, 0].astype(int), uv[idx, 1].astype(int)
        d = recon.depth[i, vi, ui]
        vis = (d <= 0) | (d > z[idx] - occlusion_margin)
        c[idx[vis]] = recon.images[i, vi[vis], ui[vis]]
        cols.append(c)
    C = np.stack(cols, 1)                               # (P, F, 3)
    cnt = np.isfinite(C[:, :, 0]).sum(1)
    good = cnt >= 3
    if good.sum() < 0.3 * len(X):
        return np.inf
    med = np.nanmedian(C[good], axis=1, keepdims=True)
    return float(np.nanmean(np.abs(C[good] - med)))


def refine_cylinder(recon: Reconstruction, center_xy, radius_range, z0: float, height: float,
                    search: float = 0.04, step: float = 0.008) -> tuple[np.ndarray, float, float]:
    """Photo-consistency search over the cylinder's axis position and radius (plane-sweep style)."""
    th = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    zs = z0 + height * np.array([0.25, 0.45, 0.65])
    T, Z = np.meshgrid(th, zs)
    nrm = np.stack([np.cos(T), np.sin(T), np.zeros_like(T)], -1).reshape(-1, 3)
    frames = range(0, recon.n, 2)
    best = (np.inf, np.asarray(center_xy, float), radius_range[0])
    offs = np.arange(-search, search + 1e-9, step)
    for r in np.linspace(radius_range[0], radius_range[1], 4):
        for dx in offs:
            for dy in offs:
                c = np.asarray(center_xy) + [dx, dy]
                X = np.c_[c[0] + r * nrm[:, 0], c[1] + r * nrm[:, 1], Z.ravel()]
                e = photo_consistency(recon, X, nrm, frames)
                if e < best[0]:
                    best = (e, c, r)
    return best[1], float(best[2]), float(best[0])


def texture_plane(recon: Reconstruction, plane: Plane, texel: float = 0.006, max_side: int = 2048,
                  chunk: int = 60_000, occlusion_margin: float = 0.12,
                  occlusion_rel: float = 0.03, exclude: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Median-of-views colour per texel. Returns (texture HxWx3 uint8, coverage HxW bool)."""
    Lu, Lv = np.linalg.norm(plane.u), np.linalg.norm(plane.v)
    W = int(np.clip(round(Lu / texel), 16, max_side))
    H = int(np.clip(round(Lv / texel), 16, max_side))
    jj, ii = np.meshgrid((np.arange(W) + 0.5) / W, (np.arange(H) + 0.5) / H)
    X = plane.origin + jj.reshape(-1, 1) * plane.u + ii.reshape(-1, 1) * plane.v
    out, cov = median_colours(recon, X, plane.normal[None], chunk, occlusion_margin, occlusion_rel=occlusion_rel,
                              exclude=exclude)
    return out.reshape(H, W, 3), cov.reshape(H, W)


def textured_cylinder(recon: Reconstruction, center_xy, radius: float, z0: float, height: float,
                      out_obj: Path, out_png: Path, world_to_local: np.ndarray | None = None,
                      texel: float = 0.0015) -> float:
    """A clean, closed, photo-textured cylinder for a can/cup/bottle. MVS rarely recovers a can's
    lid and its curved, specular side is noisy, so for round classes the fitted primitive is the
    visual too, and its texture is the median of every view of each surface point. Returns coverage."""
    from realsim.scene.texture import push_pull_fill, write_obj

    nu = int(np.clip(round(2 * np.pi * radius / texel), 64, 1024))
    nv = int(np.clip(round(height / texel), 32, 1024))
    cap = nv // 3 + 8                                   # rows of the atlas reserved for the lid
    th = (np.arange(nu) + 0.5) / nu * 2 * np.pi
    zz = z0 + (np.arange(nv) + 0.5) / nv * height
    T, Z = np.meshgrid(th, zz)                         # row 0 = bottom
    nrm = np.stack([np.cos(T), np.sin(T), np.zeros_like(T)], -1).reshape(-1, 3)
    X = np.c_[center_xy[0] + radius * nrm[:, 0], center_xy[1] + radius * nrm[:, 1], Z.ravel()]
    side, cov_s = median_colours(recon, X, nrm, occlusion_margin=0.04)
    # Lid: a disc sampled on a square grid in the top band of the atlas.
    g = (np.arange(cap) + 0.5) / cap * 2 - 1
    gx, gy = np.meshgrid(g, g)
    Xl = np.c_[center_xy[0] + radius * gx.ravel(), center_xy[1] + radius * gy.ravel(), np.full(gx.size, z0 + height)]
    lid, cov_l = median_colours(recon, Xl, np.array([[0.0, 0.0, 1.0]]), occlusion_margin=0.04)
    inside = (gx ** 2 + gy ** 2).ravel() <= 1.0
    cov_l &= inside
    atlas = np.zeros((nv + cap, max(nu, cap), 3), np.float32)
    valid = np.zeros(atlas.shape[:2], bool)
    atlas[:nv, :nu] = side.reshape(nv, nu, 3)
    valid[:nv, :nu] = cov_s.reshape(nv, nu)
    atlas[nv:, :cap] = lid.reshape(cap, cap, 3)
    valid[nv:, :cap] = cov_l.reshape(cap, cap)
    if not valid.any():
        return 0.0
    atlas = push_pull_fill(atlas, valid).clip(0, 255).astype(np.uint8)
    Image.fromarray(atlas[::-1]).save(out_png)          # image row 0 = top = highest v
    Ht, Wt = atlas.shape[:2]
    # Geometry: side quads (with a seam column) + a lid fan.
    k = 48
    a = np.linspace(0, 2 * np.pi, k + 1)
    V, UV, F = [], [], []
    for z, vv in ((z0, 0.0), (z0 + height, nv / Ht)):
        for j, t in enumerate(a):
            V.append([center_xy[0] + radius * np.cos(t), center_xy[1] + radius * np.sin(t), z])
            UV.append([t / (2 * np.pi) * nu / Wt, vv])
    for j in range(k):
        b0, b1, t0, t1 = j, j + 1, k + 1 + j, k + 2 + j
        F += [[b0, b1, t1], [b0, t1, t0]]
    c0 = len(V)
    V.append([center_xy[0], center_xy[1], z0 + height])
    UV.append([0.5 * cap / Wt, (nv + 0.5 * cap) / Ht])
    for j, t in enumerate(a):
        V.append([center_xy[0] + radius * np.cos(t), center_xy[1] + radius * np.sin(t), z0 + height])
        UV.append([(0.5 + 0.5 * np.cos(t)) * cap / Wt, (nv + (0.5 + 0.5 * np.sin(t)) * cap) / Ht])
    for j in range(k):
        F.append([c0, c0 + 1 + j, c0 + 2 + j])
    V = np.array(V)
    if world_to_local is not None:
        V = V @ world_to_local[:3, :3].T + world_to_local[:3, 3]
    write_obj(out_obj, V, np.array(F), np.array(UV))
    return float(valid.mean())


def build_backdrop(recon: Reconstruction, points: np.ndarray, table_rect: dict, assets: Path,
                   texel: float = 0.006, fallback: dict | None = None,
                   exclude: dict | None = None) -> tuple[list[str], list[str], dict]:
    """Writes assets/backdrop_<plane>.obj/.png; returns (meshes, textures, info)."""
    from realsim.scene.texture import push_pull_fill, write_obj

    planes, info = fit_room(points, recon.cam_to_world[:, :3, 3], table_rect)
    meshes, textures = [], []
    info["coverage"] = {}
    for p in planes:
        tex, cov = texture_plane(recon, p, texel=texel if p.name == "floor" else texel * 1.5, exclude=exclude)
        frac = float(cov.mean())
        info["coverage"][p.name] = round(frac, 3)
        if frac < 0.02:
            colour = np.array((fallback or {}).get(p.name, [200, 200, 200]), np.uint8)
            tex[:] = colour
        else:
            tex = push_pull_fill(tex.astype(np.float32), cov).clip(0, 255).astype(np.uint8)
        name = f"backdrop_{p.name}"
        Image.fromarray(tex).save(assets / f"{name}.png")   # row 0 = plane origin = OBJ v=1 (top)
        # A grid (not one quad) keeps MuJoCo's per-vertex lighting and shadows reasonable.
        nu, nv = 8, 8
        gu, gv = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
        V = p.origin + gu.reshape(-1, 1) * p.u + gv.reshape(-1, 1) * p.v
        UV = np.stack([gu.ravel(), 1 - gv.ravel()], 1)
        F = []
        for a in range(nv):
            for b in range(nu):
                i0 = a * (nu + 1) + b
                F += [[i0, i0 + 1, i0 + nu + 2], [i0, i0 + nu + 2, i0 + nu + 1]]
        F = np.array(F)
        # Orient faces to the plane normal (towards the room).
        tri_n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        if np.dot(tri_n[0], p.normal) < 0:
            F = F[:, ::-1]
        write_obj(assets / f"{name}.obj", V, F, UV)
        meshes.append(f"assets/{name}.obj")
        textures.append(f"assets/{name}.png")
    return meshes, textures, info

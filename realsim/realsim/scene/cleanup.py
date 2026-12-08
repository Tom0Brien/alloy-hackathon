"""Scene clean-up: turn a raw reconstruction into a tidy simulation scene.

A raw photogrammetry mesh is honest but messy. It has smears (long triangles stretched across depth
gaps), floaters (crumbs of noise), the desk top itself as a wavy, glare-streaked mesh, and a room
that was never meant to be captured, with people walking through it. Simulation scenes are usually
built the other way round: a clean environment plus distinct, well-formed objects.

This stage does that:
  * `clean_faces`: drops stretched triangles and small disconnected crumbs from any mesh piece.
  * `clean_desk`: replaces the desk's own mesh with a flat top whose texture is the median of every
    unoccluded view of each texel. Glare, smears and anything standing on it are rejected by the
    median and the depth test; flat paper stays painted on. A plain frame (slab edge and legs) goes
    under it.
  * The room is replaced by a standard simulation environment (gradient sky, checker ground plane;
    see `environment` in scene/spec.py). The photographic room box is still available
    (`environment="photo"`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from realsim.recon.base import Reconstruction


def clean_faces(V: np.ndarray, F: np.ndarray, sel: np.ndarray, max_edge: float = 0.03,
                min_area: float = 3e-4, min_extent: float = 0.015) -> np.ndarray:
    """Subset of face indices `sel` without stretched triangles and without crumbs: connected
    pieces whose total area or size is too small to be a real thing on the desk."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if len(sel) == 0:
        return sel
    tri = V[F[sel]]
    edges = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2)
    sel = sel[edges.max(1) <= max_edge]
    if len(sel) == 0:
        return sel
    f = F[sel]
    n = len(sel)
    # Faces sharing a vertex are connected: face -> vertex incidence, then face-face via vertices.
    rows = np.repeat(np.arange(n), 3)
    inc = coo_matrix((np.ones(3 * n), (rows, f.ravel())), shape=(n, V.shape[0])).tocsr()
    adj = inc @ inc.T
    ncomp, lab = connected_components(adj, directed=False)
    tri = V[f]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    comp_area = np.bincount(lab, area, ncomp)
    keep_comp = comp_area >= min_area
    lo = np.full((ncomp, 3), np.inf)
    hi = np.full((ncomp, 3), -np.inf)
    pts = tri.reshape(-1, 3)
    lab3 = np.repeat(lab, 3)
    np.minimum.at(lo, lab3, pts)
    np.maximum.at(hi, lab3, pts)
    keep_comp &= (hi - lo).max(1) >= min_extent
    return sel[keep_comp[lab]]


def face_colours(page: dict, image: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """Texture colour at each selected face's UV centroid (OBJ v=0 is the image's bottom row)."""
    uv = page["cuv"].reshape(-1, 3, 2)[sel].mean(1)
    H, W = image.shape[:2]
    x = np.clip((uv[:, 0] * (W - 1)).round().astype(int), 0, W - 1)
    y = np.clip(((1 - uv[:, 1]) * (H - 1)).round().astype(int), 0, H - 1)
    return image[y, x, :3].astype(np.float32)


def drop_desk_skin(page: dict, image: np.ndarray, sel: np.ndarray, h: float, band: float = 0.015,
                   tol: float = 34.0) -> np.ndarray:
    """Faces within `band` of the desk that are coloured like the desk are the desk itself (now a
    clean plane), not things on it: a laptop's keyboard is dark, a sheet of paper is white."""
    if len(sel) == 0:
        return sel
    low = page["centers"][sel, 2] < h + band
    col = face_colours(page, image, sel)
    flat = page["centers"][sel, 2] < h + 0.004
    ref = np.median(col[flat], 0) if flat.sum() > 50 else np.median(col[low], 0)
    desk_like = np.linalg.norm(col - ref, axis=1) < tol
    return sel[~(low & desk_like)]


def _clean_desk_texture(tex, cov, plane, origin, ex, ey, sx, sy, footprints, texel):
    """A clean desk: the desk's own wood, resynthesised seamlessly, with the sheets of paper lying on
    it kept from the capture. Everything else the median left on the desk (laptops' undersides,
    cables, smears, the shadow of whatever stood there) goes, because those things are objects of
    their own and are drawn as such; under a movable object the desk is then plain wood."""
    import cv2

    Ht, Wt = tex.shape[:2]
    bgr = tex[:, :, ::-1].copy()
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref = np.median(lab[cov].reshape(-1, 3), 0) if cov.any() else np.median(lab.reshape(-1, 3), 0)
    dist = np.linalg.norm((lab - ref) * [0.6, 1, 1], axis=2)
    # The cleanest patch of desk: closest to the desk's median colour throughout, away from the edges.
    S = int(min(128, Ht // 3, Wt // 3))
    m = max(8, min(Ht, Wt) // 12)
    best = None
    for y in range(m, max(m + 1, Ht - S - m), 12):
        for x in range(m, max(m + 1, Wt - S - m), 12):
            dd = dist[y:y + S, x:x + S]
            score = np.percentile(dd, 95) + dd.mean()
            if best is None or score < best[0]:
                best = (score, x, y)
    _, x, y = best
    crop = bgr[y:y + S, x:x + S].astype(np.float32)
    base = np.median(crop.reshape(-1, 3), 0)
    # Grain: the patch blurred along the desk's long axis keeps its streaks; mirrored both ways it tiles
    # without seams.
    along_x = Wt >= Ht
    streak = cv2.GaussianBlur(crop, (0, 0), sigmaX=25 if along_x else 0.8, sigmaY=0.8 if along_x else 25) - base
    streak = np.clip(streak, -18, 18)
    tile = np.concatenate([streak, streak[::-1]], 0)
    tile = np.concatenate([tile, tile[:, ::-1]], 1)
    wood = base + np.tile(tile, (int(np.ceil(Ht / tile.shape[0])), int(np.ceil(Wt / tile.shape[1])), 1))[:Ht, :Wt]
    # Paper: large, compact, bright and colourless regions outside the objects' footprints.
    L = lab[..., 0] * 100 / 255
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    paper = ((L > 80) & (chroma < 16) & cov).astype(np.uint8)
    under = np.zeros((Ht, Wt), np.uint8)
    for fp in footprints:
        hx, hy = fp["size"][0] / 2 + 0.01, fp["size"][1] / 2 + 0.01
        a = fp.get("yaw", 0.0)
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        w = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]) @ R.T + fp["center"]
        rel = w - origin[:2]
        px = np.stack([rel @ ex[:2] / sx * Wt, rel @ ey[:2] / sy * Ht], 1)
        cv2.fillConvexPoly(under, np.round(px).astype(np.int32), 1)
    paper &= 1 - under
    paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(paper)
    keep = np.zeros_like(paper)
    for k in range(1, n):
        _, _, w_, h_, area = stats[k]
        if area > (0.06 / texel) ** 2 and area > 0.5 * w_ * h_:      # a sheet, not a glint or a cable
            keep[lab_cc == k] = 1
    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    alpha = cv2.GaussianBlur(keep.astype(np.float32), (7, 7), 0)[..., None]
    out = alpha * bgr + (1 - alpha) * wood
    return np.clip(out, 0, 255).astype(np.uint8)[:, :, ::-1], float(keep.mean())


def _solid_png(path: Path, rgb) -> None:
    Image.fromarray(np.full((8, 8, 3), np.asarray(rgb, np.uint8), np.uint8)).save(path)


def _box_mesh(lo, hi) -> trimesh.Trimesh:
    return trimesh.creation.box(extents=np.subtract(hi, lo), transform=trimesh.transformations.translation_matrix(
        (np.asarray(lo) + np.asarray(hi)) / 2))


def clean_desk(recon: Reconstruction, rect: dict, h: float, assets: Path, frame_boxes: list[tuple],
               texel: float = 0.0015, footprints: list[dict] = ()) -> tuple[list[str], list[str], dict]:
    """Flat desk top with a median-of-views texture, plus a plain frame. Returns (meshes, textures, info)."""
    from realsim.scene.backdrop import Plane, texture_plane
    from realsim.scene.texture import push_pull_fill, write_obj

    sx, sy = rect["size"]
    yaw = rect.get("yaw", 0.0)
    c, s = np.cos(yaw), np.sin(yaw)
    ex, ey = np.array([c, s, 0.0]), np.array([-s, c, 0.0])
    centre = np.array([rect["center"][0], rect["center"][1], h])
    origin = centre - ex * sx / 2 - ey * sy / 2               # image row 0 = the -y edge; normal is +z
    plane = Plane("desk", origin, ex * sx, ey * sy)
    # Tight occlusion test: something only 2 cm proud of the desk must hide the desk behind it.
    tex, cov = texture_plane(recon, plane, texel=texel, max_side=2048, occlusion_margin=0.006,
                             occlusion_rel=0.004)
    tex = push_pull_fill(tex.astype(np.float32), cov).clip(0, 255).astype(np.uint8)
    tex, paper_frac = _clean_desk_texture(tex, cov, plane, origin, ex, ey, sx, sy, footprints, texel)
    Image.fromarray(tex).save(assets / "desk_top.png")
    # A fine grid (not one quad) so MuJoCo's per-vertex lighting and shadows look right.
    nu, nv = 24, 12
    gu, gv = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    Vt = origin + gu.reshape(-1, 1) * plane.u + gv.reshape(-1, 1) * plane.v + [0, 0, 0.0005]
    UV = np.stack([gu.ravel(), 1 - gv.ravel()], 1)
    Ft = []
    for a in range(nv):
        for b in range(nu):
            i0 = a * (nu + 1) + b
            Ft += [[i0, i0 + nu + 2, i0 + 1], [i0, i0 + nu + 1, i0 + nu + 2]]
    Ft = np.array(Ft)
    n = np.cross(Vt[Ft[0, 1]] - Vt[Ft[0, 0]], Vt[Ft[0, 2]] - Vt[Ft[0, 0]])
    if n[2] < 0:
        Ft = Ft[:, ::-1]
    write_obj(assets / "desk_top.obj", Vt, Ft, UV)
    # Frame: the desk's edge colour for the slab, a dark neutral for the legs.
    edge = np.median(tex[np.r_[0:4, -4:0]].reshape(-1, 3), 0) * 0.85
    _solid_png(assets / "desk_edge.png", edge)
    _solid_png(assets / "desk_legs.png", (45, 45, 48))
    slab, legs = frame_boxes[0], frame_boxes[1:]
    trimesh.util.concatenate([_box_mesh(*slab)]).export(assets / "desk_slab.obj")
    meshes = ["assets/desk_top.obj", "assets/desk_slab.obj"]
    textures = ["assets/desk_top.png", "assets/desk_edge.png"]
    if legs:
        trimesh.util.concatenate([_box_mesh(*b) for b in legs]).export(assets / "desk_legs.obj")
        meshes.append("assets/desk_legs.obj")
        textures.append("assets/desk_legs.png")
    return meshes, textures, {"desk_texture": list(tex.shape[:2]), "desk_coverage": round(float(cov.mean()), 3),
                              "paper_fraction": round(paper_frac, 3)}

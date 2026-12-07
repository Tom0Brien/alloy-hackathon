"""Projective texture baking: real video pixels -> UV atlas on the reconstructed meshes.

For each face we pick the keyframe that sees it most head-on, closest and unoccluded (z-test against
that frame's depth), smooth the choice across neighbouring faces to avoid seams, compensate per-frame
exposure (phones auto-expose), then warp each face's pixels from its source frame into the atlas.
Faces no frame sees get the fused TSDF colour. The result is an OBJ + PNG pair MuJoCo can load.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import trimesh

from realsim.recon.base import Reconstruction


def decimate(mesh: trimesh.Trimesh, max_faces: int, max_edge: float = 0.12) -> trimesh.Trimesh:
    """Quadric decimation, then split triangles longer than `max_edge`.

    Decimation turns flat walls into a few huge triangles that no single keyframe sees whole, and
    a face can only take its texture from a frame that sees all of it."""
    if len(mesh.faces) > max_faces:
        try:
            out = mesh.simplify_quadric_decimation(face_count=max_faces)
            if len(out.faces) > 0:
                mesh = out
        except Exception:
            pass
    if mesh.edges_unique_length.max(initial=0) > max_edge:
        colors = None
        if hasattr(mesh.visual, "vertex_colors") and len(mesh.visual.vertex_colors) == len(mesh.vertices):
            colors = np.asarray(mesh.visual.vertex_colors)
        orig = mesh.vertices.copy()
        v, f = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge)
        mesh = trimesh.Trimesh(v, f, process=False)
        if colors is not None:
            from scipy.spatial import cKDTree
            _, nn = cKDTree(orig).query(v)     # new edge vertices take the nearest original colour
            mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=colors[nn])
    return mesh


def _face_visibility(mesh: trimesh.Trimesh, recon: Reconstruction, frames: list[int]):
    """Per (frame, face) quality score; 0 where the face is not visible in that frame."""
    centroids = mesh.triangles_center
    normals = mesh.face_normals
    tri = mesh.triangles
    H, W = recon.hw
    scores = np.zeros((len(frames), len(mesh.faces)), np.float32)
    for k, i in enumerate(frames):
        w2c = recon.world_to_cam(i)
        K = recon.K[i]
        pc = centroids @ w2c[:3, :3].T + w2c[:3, 3]
        z = pc[:, 2]
        front = z > 0.05
        u = np.where(front, pc[:, 0] / np.maximum(z, 1e-6) * K[0, 0] + K[0, 2], -1)
        v = np.where(front, pc[:, 1] / np.maximum(z, 1e-6) * K[1, 1] + K[1, 2], -1)
        inside = front & (u >= 2) & (u < W - 2) & (v >= 2) & (v < H - 2)
        # All three vertices must land in the image so the warp has real pixels.
        tc = tri.reshape(-1, 3) @ w2c[:3, :3].T + w2c[:3, 3]
        tz = np.maximum(tc[:, 2], 1e-6)
        tu = (tc[:, 0] / tz * K[0, 0] + K[0, 2]).reshape(-1, 3)
        tv = (tc[:, 1] / tz * K[1, 1] + K[1, 2]).reshape(-1, 3)
        inside &= (tu.min(1) >= 0) & (tu.max(1) < W) & (tv.min(1) >= 0) & (tv.max(1) < H)
        inside &= tc[:, 2].reshape(-1, 3).min(1) > 0.05
        idx = np.flatnonzero(inside)
        d = recon.depth[i][v[idx].astype(int), u[idx].astype(int)]
        tol = np.maximum(0.015, 0.025 * z[idx])
        visible = (d > 0) & (np.abs(d - z[idx]) < tol)
        idx = idx[visible]
        view = recon.cam_to_world[i][:3, 3] - centroids[idx]
        dist = np.linalg.norm(view, axis=1)
        cosang = np.einsum("ij,ij->i", normals[idx], view / dist[:, None])
        good = cosang > 0.15
        idx, cosang, dist = idx[good], cosang[good], dist[good]
        conf = recon.conf[i][v[idx].astype(int), u[idx].astype(int)]
        scores[k, idx] = cosang ** 2 / dist * np.clip(conf, 0.1, None) ** 0.25
    return scores


def _smooth_labels(mesh: trimesh.Trimesh, scores: np.ndarray, labels: np.ndarray, iters: int = 8,
                   weight: float = 0.35) -> np.ndarray:
    """Potts-style smoothing: each face takes the frame maximising its own (normalised) view quality
    plus `weight` per edge-neighbour already using that frame. Large coherent charts mean fewer
    seams and a denser atlas. Vectorised with a sparse adjacency matrix."""
    from scipy.sparse import coo_matrix

    F = len(labels)
    adj = mesh.face_adjacency
    A = coo_matrix((np.ones(2 * len(adj)), (np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]])),
                   shape=(F, F)).tocsr()
    best = scores.max(0)
    norm = np.where(best > 0, scores / np.maximum(best, 1e-12), 0.0).T        # (F, K)
    valid = norm > 0
    for _ in range(iters):
        onehot = coo_matrix((np.ones(F), (np.arange(F), labels)), shape=(F, scores.shape[0])).tocsr()
        neighbours = (A @ onehot).toarray()
        objective = np.where(valid, norm + weight * neighbours, -np.inf)
        new = objective.argmax(1)
        new[best <= 0] = labels[best <= 0]
        if np.array_equal(new, labels):
            break
        labels = new
    return labels


def _deglare(mesh, recon, frames, scores, gains, sigma: float = 28.0) -> np.ndarray:
    """Down-weight views whose colour for a face departs from the median over all views of it.
    Specular glare (a window reflected in a glossy desk) and passing people are view-specific, while
    the surface's real colour is what most views agree on."""
    centroids = mesh.triangles_center
    n, F = scores.shape
    cols = np.full((n, F, 3), np.nan, np.float32)
    for k, i in enumerate(frames):
        vis = np.flatnonzero(scores[k] > 0)
        if len(vis) == 0:
            continue
        w2c = np.linalg.inv(recon.cam_to_world[i])
        pc = centroids[vis] @ w2c[:3, :3].T + w2c[:3, 3]
        u = (pc[:, 0] / pc[:, 2] * recon.K[i][0, 0] + recon.K[i][0, 2]).astype(int)
        v = (pc[:, 1] / pc[:, 2] * recon.K[i][1, 1] + recon.K[i][1, 2]).astype(int)
        cols[k, vis] = recon.images[i][v, u].astype(np.float32) / gains[k]
    counts = (~np.isnan(cols[..., 0])).sum(0)
    med = np.nanmedian(np.where(counts[None, :, None] >= 3, cols, np.nan), axis=0)
    dev = np.linalg.norm(cols - med[None], axis=2)
    penalty = np.where(np.isnan(dev), 1.0, np.exp(-(np.nan_to_num(dev) / sigma) ** 2))
    return (scores * np.maximum(penalty, 1e-3)).astype(np.float32)


def _exposure_gains(mesh, recon, frames, scores) -> np.ndarray:
    """Per-frame RGB gains so shared faces agree (log-domain least squares, mean gain fixed at 1)."""
    centroids = mesh.triangles_center
    n = len(frames)
    samples = np.full((n, len(centroids), 3), np.nan, np.float32)
    for k, i in enumerate(frames):
        vis = np.flatnonzero(scores[k] > 0)
        if len(vis) == 0:
            continue
        w2c = np.linalg.inv(recon.cam_to_world[i])
        pc = centroids[vis] @ w2c[:3, :3].T + w2c[:3, 3]
        u = (pc[:, 0] / pc[:, 2] * recon.K[i][0, 0] + recon.K[i][0, 2]).astype(int)
        v = (pc[:, 1] / pc[:, 2] * recon.K[i][1, 1] + recon.K[i][1, 2]).astype(int)
        samples[k, vis] = recon.images[i][v, u].astype(np.float32) + 1.0
    gains = np.ones((n, 3))
    shared = np.flatnonzero((~np.isnan(samples[:, :, 0])).sum(0) >= 2)
    if len(shared) < 50:
        return gains
    shared = shared[:: max(1, len(shared) // 4000)]
    for ch in range(3):
        rows, rhs = [], []
        for f in shared:
            ks = np.flatnonzero(~np.isnan(samples[:, f, ch]))
            logs = np.log(samples[ks, f, ch])
            for a in range(len(ks) - 1):
                r = np.zeros(n)
                r[ks[a]], r[ks[a + 1]] = 1, -1
                rows.append(r)
                rhs.append(logs[a + 1] - logs[a])
        A = np.vstack(rows + [np.ones(n) * 10])
        b = np.array(rhs + [0.0])
        g, *_ = np.linalg.lstsq(A, b, rcond=None)
        gains[:, ch] = np.exp(np.clip(g, -0.5, 0.5))
    return gains


def _components(face_ids: np.ndarray, adjacency: np.ndarray) -> list[np.ndarray]:
    """Connected components of a face subset under edge adjacency."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if len(face_ids) == 0:
        return []
    local = np.full(max(face_ids.max(), adjacency.max() if len(adjacency) else 0) + 1, -1)
    local[face_ids] = np.arange(len(face_ids))
    a, b = local[adjacency[:, 0]], local[adjacency[:, 1]]
    keep = (a >= 0) & (b >= 0)
    n = len(face_ids)
    g = coo_matrix((np.ones(keep.sum()), (a[keep], b[keep])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    order = np.argsort(lab)
    splits = np.flatnonzero(np.diff(lab[order])) + 1
    return [face_ids[c] for c in np.split(order, splits)]


def _shelf_pack(sizes: np.ndarray, width: int, pad: int) -> tuple[np.ndarray, int]:
    """Place (w, h) rects on shelves; returns top-left corners and used height."""
    order = np.argsort(-sizes[:, 1])
    pos = np.zeros_like(sizes)
    x = y = shelf = 0
    for i in order:
        w, h = sizes[i] + pad
        if x + w > width:
            x, y, shelf = 0, y + shelf, 0
        pos[i] = (x, y)
        x += w
        shelf = max(shelf, h)
    return pos, y + shelf


def bake(mesh: trimesh.Trimesh, recon: Reconstruction, out_obj: Path, atlas: int = 2048,
         max_faces: int = 60_000, max_frames: int = 40, world_to_local: np.ndarray | None = None) -> dict:
    """Bake `mesh` (world frame) with video texture. Writes out_obj + .png; returns stats.

    Projective charts: faces are grouped by the keyframe chosen to texture them and split into
    connected patches. A patch's UV layout is simply its projection into that keyframe, so the
    atlas is a set of image crops copied verbatim (at native resolution when they fit). No UV
    unwrapping, no per-face resampling, and texture detail matches the video.

    `world_to_local` re-expresses the written vertices in a body frame (objects that move).
    """
    vertex_colors = None
    mesh = decimate(mesh, max_faces)
    if hasattr(mesh.visual, "vertex_colors") and len(mesh.visual.vertex_colors) == len(mesh.vertices):
        vertex_colors = np.asarray(mesh.visual.vertex_colors)[:, :3].astype(np.float32)

    frames = list(np.linspace(0, recon.n - 1, min(recon.n, max_frames)).round().astype(int))
    scores = _face_visibility(mesh, recon, frames)
    gains = _exposure_gains(mesh, recon, frames, scores)
    scores = _deglare(mesh, recon, frames, scores, gains)
    labels = scores.argmax(0)
    seen = scores.max(0) > 0
    labels = _smooth_labels(mesh, scores, labels)
    H, W = recon.hw
    pad = 6

    charts = []                                   # (frame k, faces, corner pixel coords (F,3,2), x0, y0, w, h)
    for k in np.unique(labels[seen]):
        i = frames[k]
        w2c = np.linalg.inv(recon.cam_to_world[i])
        K = recon.K[i]
        for comp in _components(np.flatnonzero(seen & (labels == k)), mesh.face_adjacency):
            pc = mesh.vertices[mesh.faces[comp]].reshape(-1, 3) @ w2c[:3, :3].T + w2c[:3, 3]
            uv = (pc[:, :2] / pc[:, 2:3] * np.diag(K)[:2] + K[:2, 2]).reshape(-1, 3, 2)
            uv = np.clip(uv, 0, [W - 1, H - 1])
            lo = np.floor(uv.reshape(-1, 2).min(0)).astype(int)
            hi = np.ceil(uv.reshape(-1, 2).max(0)).astype(int) + 1
            charts.append((k, comp, uv, lo, hi - lo))
    unseen = np.flatnonzero(~seen)

    sizes = np.array([c[4] for c in charts] or np.zeros((0, 2)), int).reshape(-1, 2)
    cell = 2                                       # flat-colour cells for unseen faces
    palette_rows = int(np.ceil(len(unseen) * cell / atlas)) * cell if len(unseen) else 0
    scale = 1.0
    for _ in range(40):
        scaled = np.maximum(np.ceil(sizes * scale).astype(int), 1)
        pos, used = _shelf_pack(scaled, atlas, pad)
        if used + palette_rows <= atlas:
            break
        scale *= 0.9 * np.sqrt((atlas - palette_rows) / max(used, 1))
    tex = np.zeros((atlas, atlas, 3), np.uint8)
    filled = np.zeros((atlas, atlas), np.uint8)
    face_uv = np.zeros((len(mesh.faces), 3, 2))
    imgs = {}
    for (k, comp, uv, lo, size), (px, py), (sw, sh) in zip(charts, pos, scaled):
        if k not in imgs:
            imgs[k] = np.clip(recon.images[frames[k]].astype(np.float32) / gains[k], 0, 255).astype(np.uint8)
        crop = imgs[k][lo[1]:lo[1] + size[1], lo[0]:lo[0] + size[0]]
        crop = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1 else crop
        hh, ww = crop.shape[:2]
        tex[py:py + hh, px:px + ww] = crop
        local = (uv - lo) * scale + [px, py]
        mask = np.zeros((hh, ww), np.uint8)
        for tri in (uv - lo) * scale:
            cv2.fillConvexPoly(mask, np.round(tri * 4).astype(np.int32), 1, shift=2)
        filled[py:py + hh, px:px + ww] |= cv2.dilate(mask, np.ones((5, 5), np.uint8))
        face_uv[comp] = local
    if len(unseen):
        base = atlas - palette_rows
        cols = vertex_colors[mesh.faces[unseen]].mean(1) if vertex_colors is not None else np.full((len(unseen), 3), 128)
        per_row = atlas // cell
        for j, f in enumerate(unseen):
            cx, cy = (j % per_row) * cell, base + (j // per_row) * cell
            tex[cy:cy + cell, cx:cx + cell] = cols[j]
            filled[cy:cy + cell, cx:cx + cell] = 1
            face_uv[f] = [cx + cell / 2, cy + cell / 2]
    tex = push_pull_fill(tex, filled > 0)          # gutters take nearby chart colours, not black

    uvs = face_uv.reshape(-1, 2) / atlas
    uvs[:, 1] = 1.0 - uvs[:, 1]                   # OBJ v points up; image rows go down
    verts = mesh.vertices
    if world_to_local is not None:
        verts = verts @ world_to_local[:3, :3].T + world_to_local[:3, 3]
    out_obj = Path(out_obj)
    out_png = out_obj.with_suffix(".png")
    cv2.imwrite(str(out_png), cv2.cvtColor(tex, cv2.COLOR_RGB2BGR))
    write_obj(out_obj, verts, mesh.faces, uvs, per_corner=True)
    return {"faces": int(len(mesh.faces)), "seen_fraction": float(seen.mean()), "texture": out_png.name,
            "charts": len(charts), "texel_scale": round(float(scale), 3),
            "frames_used": int(len(np.unique(labels[seen]))) if seen.any() else 0}


def push_pull_fill(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill invalid texels from a mask-weighted image pyramid (pull: average valid texels down;
    push: fill holes from the coarser level). Texture filtering and mip-mapping then blend
    against plausible neighbouring colours instead of black gutters."""
    levels = [(img.astype(np.float32) * valid[..., None], valid.astype(np.float32))]
    while min(levels[-1][1].shape) > 4:
        c, w = levels[-1]
        h2, w2 = c.shape[0] // 2, c.shape[1] // 2
        c2 = c[: 2 * h2, : 2 * w2].reshape(h2, 2, w2, 2, 3).sum((1, 3))
        ww = w[: 2 * h2, : 2 * w2].reshape(h2, 2, w2, 2).sum((1, 3))
        levels.append((c2, ww))
    c, w = levels[-1]
    overall = c.reshape(-1, 3).sum(0) / max(w.sum(), 1e-6)
    fill = np.where(w[..., None] > 0, c / np.maximum(w[..., None], 1e-6), overall)
    for c, w in reversed(levels[:-1]):
        up = cv2.resize(fill, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
        mean = c / np.maximum(w[..., None], 1e-6)
        fill = np.where(w[..., None] > 0, mean, up)
    out = img.copy()
    out[~valid] = np.clip(fill[~valid], 0, 255).astype(np.uint8)
    return out


def write_obj(path: Path, verts: np.ndarray, faces: np.ndarray, uvs: np.ndarray | None = None,
              per_corner: bool = False) -> None:
    """Minimal OBJ writer (MuJoCo reads v/vt/f; normals are recomputed).

    per_corner: `uvs` has one entry per face corner (F*3), so seams need no duplicated vertices."""
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    if uvs is not None:
        lines += [f"vt {u:.6f} {v:.6f}" for u, v in uvs]
        if per_corner:
            lines += [f"f {a + 1}/{3 * j + 1} {b + 1}/{3 * j + 2} {c + 1}/{3 * j + 3}"
                      for j, (a, b, c) in enumerate(faces)]
        else:
            lines += [f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}" for a, b, c in faces]
    else:
        lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
    Path(path).write_text("\n".join(lines) + "\n")

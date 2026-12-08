"""Stage 4 runner: robot camera recording + reference video -> photoreal camera feed.

Per frame: retrieve the reference keyframes that best see what the robot camera sees, reproject their
real pixels into the robot view with the simulator's depth, re-apply the robot's shadow, and fill
whatever no reference saw with the simulator render. Then an image model (on keyframes, propagated by
optical flow) or a video model (Cosmos, whole clip) removes the remaining seams and synthetic look.
Outputs: <camera>.mp4 (final), <camera>_composite.mp4 (real pixels, no model) and a side-by-side
<camera>_compare.mp4 (sim | composite | enhanced) for review.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

from realsim.enhance.backends.base import get_backend
from realsim.enhance.reproject import composite_frame, reproject, retrieve
from realsim.enhance.temporal import propagate
from realsim.project import Run, read_json, write_json
from realsim.recon.base import Reconstruction


def _write(path: Path, frames, fps):
    with imageio.get_writer(path, fps=fps, quality=8, macro_block_size=8) as w:
        for f in frames:
            w.append_data(f)


def enhance_camera(run: Run, task: str, camera: str, backend: str = "classical", keyframe_every: int = 8,
                   n_refs: int = 3, model: str | None = None, max_frames: int | None = None) -> dict:
    tdir = run.task(task)
    meta = read_json(tdir / "cameras.json")
    fps = meta["fps"]
    rec = np.load(tdir / f"{camera}.npz")
    sim = [np.asarray(f) for f in imageio.get_reader(tdir / f"{camera}.mp4")]
    dh, dw = rec["depth"].shape[1:3]
    if sim and sim[0].shape[:2] != (dh, dw):           # encoder padding: match the depth/seg frames
        sim = [cv2.resize(f, (dw, dh), interpolation=cv2.INTER_AREA) for f in sim]
    n = min(len(sim), len(rec["t"]), max_frames or 10 ** 9)
    recon = Reconstruction.load(run.recon_npz)
    K = rec["K"]
    shade = rec["shade"] if "shade" in rec.files else None

    # In a studio scene only the captured work area has real pixels behind it; the sky and the checker
    # floor must not be painted with the room the video happened to film.
    region = None
    spec_path = run.scene_json
    if spec_path.exists():
        spec_js = read_json(spec_path)
        if spec_js.get("environment") == "studio":
            sup = [o for o in spec_js["objects"] if o.get("role") == "support"]
            if sup:
                top = sup[0]["collision"][0]
                region = (np.array(top["pos"][:2]), np.array(top["size"][:2]) + 0.05, top["pos"][2])
    composites, ref_ids, coverage = [], [], []
    for t in range(n):
        depth = rec["depth"][t].astype(np.float32)
        static = (rec["seg"][t] == 0) & np.isfinite(depth) & (depth < 30)
        if region is not None:
            hh_, ww_ = depth.shape
            vv, uu = np.mgrid[0:hh_, 0:ww_]
            Kt = K[t] if K.ndim == 3 else K
            X = np.stack([(uu - Kt[0, 2]) / Kt[0, 0] * depth, (vv - Kt[1, 2]) / Kt[1, 1] * depth, depth], -1)
            T = rec["cam_to_world"][t]
            W_ = X @ T[:3, :3].T + T[:3, 3]
            static &= (np.abs(W_[..., 0] - region[0][0]) < region[1][0]) & \
                (np.abs(W_[..., 1] - region[0][1]) < region[1][1]) & (W_[..., 2] > region[2] - 0.02)
        refs = retrieve(recon, rec["cam_to_world"][t], K, depth, static, k=n_refs, seed=t)
        ids = [j for j, _ in refs]
        real, weight = reproject(recon, ids, rec["cam_to_world"][t], K, depth, static)
        composites.append(composite_frame(sim[t], real, weight, None if shade is None else shade[t]))
        ref_ids.append(ids)
        coverage.append(float((weight > 0).sum() / max(static.sum(), 1)))

    out_dir = run.enhanced(task)
    _write(out_dir / f"{camera}_composite.mp4", composites, fps)
    engine = get_backend(backend, **({"model": model} if model and backend in ("gemini", "openai") else {}))
    if region is not None and backend == "classical":
        # Studio scene: the real pixels are already in the composite; a whole-frame colour transfer
        # towards the filmed room would only grey out the sky and the floor.
        final = composites
    elif engine.temporal:
        refs = [recon.images[ref_ids[0][0]]] if ref_ids[0] else [recon.images[0]]
        final = engine.enhance_clip(out_dir / f"{camera}_cosmos", composites, rec["depth"][:n], rec["seg"][:n],
                                    refs, fps)
    else:
        keys = list(range(0, n, keyframe_every)) + ([n - 1] if (n - 1) % keyframe_every else [])
        enhanced = {}
        for k in keys:
            refs = [_fit(recon.images[j], composites[k].shape) for j in ref_ids[k][:2]]
            enhanced[k] = engine.enhance(composites[k], refs)
        final = propagate(composites, enhanced) if keyframe_every > 1 else [enhanced[k] for k in range(n)]
    _write(out_dir / f"{camera}.mp4", final, fps)
    side = [np.hstack([s, c, f]) for s, c, f in zip(sim[:n], composites, final)]
    _write(out_dir / f"{camera}_compare.mp4", side, fps)
    stats = {"camera": camera, "frames": n, "backend": backend, "keyframe_every": keyframe_every,
             "mean_real_pixel_coverage": round(float(np.mean(coverage)), 3),
             "references_used": sorted({j for ids in ref_ids for j in ids})}
    write_json(out_dir / f"{camera}.json", stats)
    return stats


def enhance_task(run: Run, task: str, backend: str = "classical", **kw) -> list[dict]:
    meta = read_json(run.task(task) / "cameras.json")
    return [enhance_camera(run, task, cam, backend, **kw) for cam in meta["cameras"]]


def _fit(img: np.ndarray, shape) -> np.ndarray:
    h, w = shape[:2]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

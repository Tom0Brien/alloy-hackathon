"""Train a 3D Gaussian splat of the capture with gsplat (CUDA), in the scene's metric frame.

Optional: the textured-mesh MuJoCo render works without it. With it, the static background is
rendered as a splat (view-dependent, much closer to the photo), objects are rendered from their own
Gaussians moved by their simulated pose, and the robot is composited by depth (`render/hybrid.py`).
This is the SplatSim / RoboGSim / DISCOVERSE recipe. NOT exercised by the CPU test-suite.

Poses are fixed from the reconstruction (already metric, gravity-aligned), so the splat lands in
exactly the frame of the MuJoCo scene. Depth supervision from the reconstruction keeps the Gaussians
on surfaces, which matters for depth compositing with the robot.
"""

from __future__ import annotations

import math

import numpy as np

from realsim.geometry import quat_to_mat, read_ply
from realsim.project import Run, write_json
from realsim.recon.base import Reconstruction
from realsim.scene.spec import SceneSpec

SH_C0 = 0.28209479177387814


def train_splat(run: Run, iters: int = 7000, sh_degree: int = 3, depth_weight: float = 0.1,
                device: str = "cuda") -> dict:
    import torch
    import torch.nn.functional as F
    from gsplat import rasterization
    from gsplat.strategy import DefaultStrategy
    from scipy.spatial import cKDTree

    recon = Reconstruction.load(run.recon_npz)
    pts, cols = read_ply(run.recon / "points.ply")
    cols = (np.full((len(pts), 3), 128) if cols is None else cols).astype(np.float32) / 255.0
    d, _ = cKDTree(pts).query(pts, k=4)
    dist = np.sqrt(np.mean(d[:, 1:] ** 2, axis=1)).clip(1e-4, 0.05)

    n = len(pts)
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)  # noqa: E731
    sh = torch.zeros(n, (sh_degree + 1) ** 2, 3, device=device)
    sh[:, 0] = (t(cols) - 0.5) / SH_C0
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(t(pts)),
        "scales": torch.nn.Parameter(t(np.log(np.repeat(dist[:, None], 3, 1)))),
        "quats": torch.nn.Parameter(t(np.tile([1.0, 0, 0, 0], (n, 1)))),
        "opacities": torch.nn.Parameter(t(np.full(n, -2.0))),      # logit(~0.12)
        "sh0": torch.nn.Parameter(sh[:, :1].contiguous()),
        "shN": torch.nn.Parameter(sh[:, 1:].contiguous()),
    })
    scene_scale = float(np.linalg.norm(recon.cam_to_world[:, :3, 3] - recon.cam_to_world[:, :3, 3].mean(0), axis=1).max())
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3,
           "shN": 2.5e-3 / 20}
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15)
                  for k, lr in lrs.items()}
    strategy = DefaultStrategy(refine_stop_iter=int(iters * 0.6))
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)

    images = t(recon.images.astype(np.float32) / 255.0)
    depths = t(recon.depth)
    viewmats = t(np.linalg.inv(recon.cam_to_world))
    Ks = t(recon.K)
    H, W = recon.hw
    rng = np.random.default_rng(0)
    for step in range(iters):
        i = int(rng.integers(recon.n))
        degree = min(step // 1000, sh_degree)
        renders, alphas, info = rasterization(
            params["means"], F.normalize(params["quats"], dim=-1), torch.exp(params["scales"]),
            torch.sigmoid(params["opacities"]), torch.cat([params["sh0"], params["shN"]], 1),
            viewmats[i:i + 1], Ks[i:i + 1], W, H, sh_degree=degree, render_mode="RGB+ED",
            absgrad=False, packed=False)
        rgb, depth = renders[0, ..., :3], renders[0, ..., 3]
        strategy.step_pre_backward(params, optimizers, state, step, info)
        l1 = (rgb - images[i]).abs().mean()
        ssim = _ssim(rgb.permute(2, 0, 1)[None], images[i].permute(2, 0, 1)[None])
        loss = 0.8 * l1 + 0.2 * (1 - ssim)
        valid = depths[i] > 0
        if depth_weight > 0 and valid.any():
            loss = loss + depth_weight * ((depth - depths[i]).abs()[valid] / depths[i][valid]).mean()
        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
        if step % 500 == 0:
            print(f"splat step {step}/{iters} loss {loss.item():.4f} gaussians {len(params['means'])}")

    out = {k: v.detach().cpu().numpy() for k, v in params.items()}
    path = run.splat / "splat.ply"
    write_splat_ply(path, out)
    groups = assign_objects(run, out["means"])
    write_json(run.splat / "objects.json", groups)
    return {"gaussians": int(len(out["means"])), "ply": str(path), "objects": {k: len(v["indices"])
                                                                              for k, v in groups.items()}}


def assign_objects(run: Run, means: np.ndarray, pad: float = 0.012) -> dict:
    """Gaussians inside each dynamic object's box move with that object in the hybrid renderer."""
    spec = SceneSpec.load(run.scene_json)
    groups = {}
    for o in spec.dynamic():
        R = quat_to_mat(o.quat)
        local = (means - np.array(o.pos)) @ R
        inside = np.all(np.abs(local) <= o.half_extents() + pad, axis=1)
        groups[o.id] = {"indices": np.flatnonzero(inside).tolist(), "initial_pos": o.pos, "initial_quat": o.quat}
    return groups


def write_splat_ply(path, p: dict) -> None:
    """Standard 3DGS PLY (readable by common splat viewers)."""
    n = len(p["means"])
    sh0 = p["sh0"].reshape(n, -1)
    shN = p["shN"].transpose(0, 2, 1).reshape(n, -1)
    fields = (["x", "y", "z"] + [f"f_dc_{i}" for i in range(sh0.shape[1])] +
              [f"f_rest_{i}" for i in range(shN.shape[1])] + ["opacity"] +
              [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    data = np.concatenate([p["means"], sh0, shN, p["opacities"][:, None], p["scales"], p["quats"]], 1).astype("<f4")
    header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n + \
        "".join(f"property float {f}\n" for f in fields) + "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode())
        f.write(data.tobytes())


def _ssim(x, y, window: int = 11):
    import torch
    import torch.nn.functional as F

    c1, c2 = 0.01 ** 2, 0.03 ** 2
    g = torch.exp(-((torch.arange(window, device=x.device) - window // 2) ** 2) / (2 * 1.5 ** 2))
    g = (g / g.sum())
    k = (g[:, None] @ g[None, :]).expand(x.shape[1], 1, window, window).contiguous()
    blur = lambda z: F.conv2d(z, k, padding=window // 2, groups=x.shape[1])  # noqa: E731
    mx, my = blur(x), blur(y)
    sxx, syy, sxy = blur(x * x) - mx ** 2, blur(y * y) - my ** 2, blur(x * y) - mx * my
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return s.mean()


__all__ = ["train_splat", "assign_objects", "math"]

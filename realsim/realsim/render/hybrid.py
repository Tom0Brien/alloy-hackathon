"""Hybrid rendering: Gaussian-splat scene + MuJoCo robot, composited by depth.

The splat shows the real room (view-dependent, photographic); each dynamic object's Gaussians are
moved rigidly by the object's simulated pose; the robot (and anything with no Gaussians) comes from
MuJoCo, and wins a pixel when it is nearer than the splat. Without a splat, `composite` simply returns
the MuJoCo render, so callers do not need to branch.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from realsim.geometry import quat_to_mat
from realsim.project import read_json


class SplatScene:
    """Loads splat.ply + objects.json; renders with gsplat (CUDA). Not exercised by CPU tests."""

    def __init__(self, splat_dir: Path, device: str = "cuda"):
        import torch

        self.torch = torch
        self.device = device
        p = _read_splat_ply(Path(splat_dir) / "splat.ply")
        self.groups = read_json(Path(splat_dir) / "objects.json")
        t = lambda a: torch.tensor(a, dtype=torch.float32, device=device)  # noqa: E731
        self.means0 = t(p["means"])
        self.quats0 = torch.nn.functional.normalize(t(p["quats"]), dim=-1)
        self.scales = torch.exp(t(p["scales"]))
        self.opacities = torch.sigmoid(t(p["opacities"]))
        self.colors = t(np.concatenate([p["sh0"], p["shN"]], 1))
        self.sh_degree = int(np.sqrt(self.colors.shape[1])) - 1
        self.index = {k: torch.tensor(v["indices"], dtype=torch.long, device=device) for k, v in self.groups.items()}

    def render(self, cam_to_world: np.ndarray, K: np.ndarray, width: int, height: int,
               object_poses: dict[str, tuple[np.ndarray, np.ndarray]]):
        """object_poses: id -> (pos, 3x3 rot) now. Returns rgb uint8 (H, W, 3) and depth (H, W)."""
        from gsplat import rasterization

        torch = self.torch
        means, quats = self.means0.clone(), self.quats0.clone()
        for oid, (pos, rot) in object_poses.items():
            if oid not in self.index or len(self.index[oid]) == 0:
                continue
            g = self.groups[oid]
            R0 = quat_to_mat(g["initial_quat"])
            dR = rot @ R0.T
            dt = np.asarray(pos) - dR @ np.asarray(g["initial_pos"])
            idx = self.index[oid]
            dRt = torch.tensor(dR, dtype=torch.float32, device=self.device)
            means[idx] = means[idx] @ dRt.T + torch.tensor(dt, dtype=torch.float32, device=self.device)
            quats[idx] = _quat_mul(torch.tensor(_mat_quat(dR), dtype=torch.float32, device=self.device), quats[idx])
        viewmat = torch.tensor(np.linalg.inv(cam_to_world), dtype=torch.float32, device=self.device)[None]
        Kt = torch.tensor(K, dtype=torch.float32, device=self.device)[None]
        with torch.no_grad():
            out, alpha, _ = rasterization(means, quats, self.scales, self.opacities, self.colors, viewmat, Kt,
                                          width, height, sh_degree=self.sh_degree, render_mode="RGB+ED")
        rgb = (out[0, ..., :3].clamp(0, 1) * 255).byte().cpu().numpy()
        depth = out[0, ..., 3].cpu().numpy()
        depth[alpha[0, ..., 0].cpu().numpy() < 0.5] = np.inf
        return rgb, depth


def composite(sim_rgb, sim_depth, seg, bg_rgb=None, bg_depth=None, robot_class: int = 1, margin: float = 0.01):
    """Robot pixels from MuJoCo where nearer than the background; everything else from the splat."""
    if bg_rgb is None:
        return sim_rgb
    robot = (seg == robot_class) & (sim_depth < bg_depth + margin)
    unknown = ~np.isfinite(bg_depth)              # splat has nothing there: keep the MuJoCo render
    return np.where((robot | unknown)[..., None], sim_rgb, bg_rgb)


def _quat_mul(a, b):
    import torch

    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def _mat_quat(R):
    from realsim.geometry import mat_to_quat
    return mat_to_quat(R)


def _read_splat_ply(path: Path) -> dict:
    with open(path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            header += f.readline()
        names = [line.split()[-1].decode() for line in header.splitlines() if line.startswith(b"property")]
        data = np.frombuffer(f.read(), dtype="<f4").reshape(-1, len(names))
    col = {n: i for i, n in enumerate(names)}
    dc = [col[n] for n in names if n.startswith("f_dc_")]
    rest = [col[n] for n in names if n.startswith("f_rest_")]
    n = len(data)
    shN = data[:, rest].reshape(n, 3, -1).transpose(0, 2, 1) if rest else np.zeros((n, 0, 3), np.float32)
    return {"means": data[:, [col["x"], col["y"], col["z"]]], "sh0": data[:, dc].reshape(n, 1, 3), "shN": shN,
            "opacities": data[:, col["opacity"]], "scales": data[:, [col[f"scale_{i}"] for i in range(3)]],
            "quats": data[:, [col[f"rot_{i}"] for i in range(4)]]}

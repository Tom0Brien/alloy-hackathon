"""Replay a robot rollout along the capture video's own camera path, next to the real video.

The rollout's joint trajectory is re-rendered from a smoothly interpolated path through the capture's
camera poses (the phone's actual motion), so each output frame shows the real video on the left and
the digital twin with the robot at the same viewpoint on the right. Matching viewpoints is the most
direct way to show how faithful the twin is, and the robot appears exactly where it would stand in
the real room.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp

from realsim.project import Run, read_json
from realsim.recon.base import Reconstruction


def camera_path(recon: Reconstruction, times: np.ndarray, n: int, smooth: int = 3):
    """Smooth path through keyframe poses ordered by capture time; returns n poses and their times."""
    order = np.argsort(times)
    t = times[order]
    P = recon.cam_to_world[order]
    keep = np.r_[True, np.diff(t) > 1e-6]
    t, P = t[keep], P[keep]
    pos = P[:, :3, 3]
    if smooth > 1:                              # light moving average: hand-held jitter, not motion
        k = np.ones(smooth) / smooth
        pos = np.stack([np.convolve(np.pad(pos[:, i], smooth // 2, mode="edge"), k, mode="valid") for i in range(3)], 1)
    tq = np.linspace(t[0], t[-1], n)
    spline = CubicSpline(t, pos)
    slerp = Slerp(t, Rotation.from_matrix(P[:, :3, :3]))
    out = np.tile(np.eye(4), (n, 1, 1))
    out[:, :3, 3] = spline(tq)
    out[:, :3, :3] = slerp(tq).as_matrix()
    return out, tq


def replay(run: Run, task: str, out: Path | None = None, width: int = 540, video: Path | None = None) -> Path:
    import mujoco

    from realsim.render.mj import ProbeRenderer

    tdir = run.task(task)
    qpos = np.load(tdir / "qpos.npy")
    recon = Reconstruction.load(run.recon_npz)
    index = read_json(run.frames / "index.json")
    by_file = {f["file"]: f["time_s"] for f in index["frames"]}
    times = np.array([by_file.get(Path(f).name, i) for i, f in enumerate(recon.frame_files)], float)
    poses, tq = camera_path(recon, times, len(qpos))
    H0, W0 = recon.hw
    height = int(round(width * H0 / W0 / 16) * 16)
    K = recon.K[0].copy()
    K[0] *= width / W0
    K[1] *= height / H0

    model = mujoco.MjModel.from_binary_path(str(run.scene / "robot_scene.mjb"))
    data = mujoco.MjData(model)
    r = ProbeRenderer(model, data, width, height)
    video = Path(video or index["video"])
    reader = imageio.get_reader(video)
    fps_v = float(index.get("fps", 30))
    out = Path(out or run.enhanced(task) / "replay_side_by_side.mp4")
    fps = read_json(tdir / "cameras.json")["fps"]
    frames_v = {}
    with imageio.get_writer(out, fps=fps, quality=8, macro_block_size=16) as w, \
            imageio.get_writer(out.with_name("replay_sim.mp4"), fps=fps, quality=8, macro_block_size=16) as ws:
        for i, q in enumerate(qpos):
            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            r.set_pose(poses[i], K)
            sim = r.rgb()
            j = int(round(tq[i] * fps_v))
            if j not in frames_v:
                try:
                    frames_v = {j: reader.get_data(j)}
                except IndexError:
                    pass
            real = frames_v.get(j, np.zeros_like(sim))
            real = cv2.resize(real, (width, height), interpolation=cv2.INTER_AREA)
            ws.append_data(sim)
            w.append_data(np.hstack([real, sim]))
    r.close()
    reader.close()
    return out

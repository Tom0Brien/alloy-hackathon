"""NVIDIA Cosmos Transfer hook: sim-to-real video conditioned on depth, segmentation and edges.

Cosmos Transfer is a video world model built for exactly this (sim -> photoreal, temporally
consistent), and runs locally on a large GPU. Its CLI and spec format change between releases
(Transfer 1 -> 2.5 -> Cosmos 3), so this backend writes the control videos and a spec JSON and runs a
command you configure:

    export REALSIM_COSMOS_CMD='python -m <cosmos inference module> --spec {spec} --output {out}'

{spec} is replaced with the spec path and {out} with the expected output mp4. The spec holds the
prompt, the composite RGB video (the reprojected real pixels: use it as the `vis` control or as
the input video), depth, segmentation and edge control videos, plus a reference frame from the
capture. Adapt the field names to the release you install. Not exercised by CPU tests.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

from realsim.enhance.backends.base import PROMPT, Backend


class CosmosBackend(Backend):
    name = "cosmos"
    temporal = True

    def __init__(self, command: str | None = None, control_weights: dict | None = None):
        self.command = command or os.environ.get("REALSIM_COSMOS_CMD")
        if not self.command:
            raise RuntimeError("set REALSIM_COSMOS_CMD (see realsim/enhance/backends/cosmos.py)")
        self.weights = control_weights or {"vis": 0.4, "depth": 0.5, "seg": 0.4, "edge": 0.6}

    def enhance_clip(self, work: Path, composite: list[np.ndarray], depth: np.ndarray, seg: np.ndarray,
                     references: list[np.ndarray], fps: int, prompt: str = PROMPT) -> list[np.ndarray]:
        work.mkdir(parents=True, exist_ok=True)

        def write(name, frames):
            path = work / f"{name}.mp4"
            with imageio.get_writer(path, fps=fps, quality=9, macro_block_size=8) as w:
                for f in frames:
                    w.append_data(f)
            return str(path)

        d = np.asarray(depth, np.float32)
        finite = d[np.isfinite(d) & (d < 50)]
        hi = np.percentile(finite, 99) if finite.size else 1.0
        depth_vis = [np.repeat((255 * (1 - np.clip(x / hi, 0, 1)))[..., None], 3, 2).astype(np.uint8) for x in d]
        palette = (np.random.default_rng(0).integers(40, 255, (256, 3))).astype(np.uint8)
        palette[0] = 0
        seg_vis = [palette[s] for s in seg]
        edges = [np.repeat(cv2.Canny(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), 60, 160)[..., None], 3, 2) for f in composite]
        ref_path = work / "reference.png"
        imageio.imwrite(ref_path, references[0])
        out = work / "cosmos_out.mp4"
        spec = {"prompt": prompt, "input_video_path": write("composite", composite),
                "controls": {"vis": {"input_control": write("composite_vis", composite), "control_weight": self.weights["vis"]},
                             "depth": {"input_control": write("depth", depth_vis), "control_weight": self.weights["depth"]},
                             "seg": {"input_control": write("seg", seg_vis), "control_weight": self.weights["seg"]},
                             "edge": {"input_control": write("edge", edges), "control_weight": self.weights["edge"]}},
                "reference_image": str(ref_path), "fps": fps, "output": str(out)}
        spec_path = work / "cosmos_spec.json"
        spec_path.write_text(json.dumps(spec, indent=2))
        cmd = self.command.format(spec=shlex.quote(str(spec_path)), out=shlex.quote(str(out)))
        subprocess.run(cmd, shell=True, check=True)
        frames = [np.asarray(f) for f in imageio.get_reader(out)]
        h, w = composite[0].shape[:2]
        return [cv2.resize(f[..., :3], (w, h), interpolation=cv2.INTER_AREA) for f in frames[: len(composite)]]

    def enhance(self, frame, references, prompt=PROMPT):
        raise NotImplementedError("cosmos works on whole clips; the pipeline calls enhance_clip")

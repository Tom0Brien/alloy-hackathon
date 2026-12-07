"""Temporal consistency for per-image models: enhance keyframes, propagate the change by optical flow.

Running an image model on every frame flickers (each call hallucinates slightly differently) and is
expensive. Instead we enhance every Nth frame and carry the *residual* (enhanced - composite) to the
frames in between along optical flow computed on the composites, which are temporally stable. Frames
keep their own exact structure (the composite) and inherit the model's corrections; forward-backward
flow consistency down-weights occluded or disoccluded pixels.
"""

from __future__ import annotations

import cv2
import numpy as np


class Flow:
    def __init__(self):
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def __call__(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Flow mapping pixels of a to b (a(x) ~ b(x + flow))."""
        ga, gb = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (a, b))
        return self.dis.calc(ga, gb, None)


def warp(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def consistency(fwd: np.ndarray, bwd: np.ndarray, tol: float = 1.5) -> np.ndarray:
    """Weight in [0, 1]: 1 where following the flow there and back returns to the start."""
    err = np.linalg.norm(fwd + warp(bwd, fwd), axis=2)
    return np.exp(-(err / tol) ** 2).astype(np.float32)


def propagate(composites: list[np.ndarray], keyframes: dict[int, np.ndarray]) -> list[np.ndarray]:
    flow = Flow()
    keys = sorted(keyframes)
    residual = {k: keyframes[k].astype(np.float32) - composites[k].astype(np.float32) for k in keys}
    out = []
    for t, comp in enumerate(composites):
        if t in keyframes:
            out.append(keyframes[t])
            continue
        prev = max([k for k in keys if k < t], default=None)
        nxt = min([k for k in keys if k > t], default=None)
        acc = np.zeros(comp.shape, np.float32)
        wsum = np.zeros(comp.shape[:2], np.float32)
        for k in (prev, nxt):
            if k is None:
                continue
            fwd, bwd = flow(comp, composites[k]), flow(composites[k], comp)
            w = consistency(fwd, bwd)
            span = (nxt - prev) if prev is not None and nxt is not None else 1
            w *= (1 - abs(t - k) / span) if span > 1 else 1.0
            acc += warp(residual[k], fwd) * w[..., None]
            wsum += w
        delta = acc / np.maximum(wsum, 1e-6)[..., None]
        out.append(np.clip(comp.astype(np.float32) + delta, 0, 255).astype(np.uint8))
    return out

"""No-model baseline: match the composite's colour statistics to the real references (Reinhard in Lab).

Used by the CPU tests and as a sanity floor: any image model should beat it on realism while
staying as faithful to geometry.
"""

from __future__ import annotations

import cv2
import numpy as np

from realsim.enhance.backends.base import PROMPT, Backend


class ClassicalBackend(Backend):
    name = "classical"

    def __init__(self, strength: float = 0.6):
        self.strength = strength

    def enhance(self, frame, references, prompt=PROMPT):
        if not references:
            return frame
        src = cv2.cvtColor(frame, cv2.COLOR_RGB2LAB).astype(np.float32)
        ref = np.concatenate([cv2.cvtColor(r, cv2.COLOR_RGB2LAB).reshape(-1, 3) for r in references]).astype(np.float32)
        mu_s, sd_s = src.reshape(-1, 3).mean(0), src.reshape(-1, 3).std(0) + 1e-6
        mu_r, sd_r = ref.mean(0), ref.std(0) + 1e-6
        out = (src - mu_s) / sd_s * sd_r + mu_r
        out = src + self.strength * (out - src)
        return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)

"""OpenAI GPT Image edits with multiple input images."""

from __future__ import annotations

import base64
import io
import os
import time

import numpy as np
from PIL import Image

from realsim.enhance.backends.base import PROMPT, Backend


def _png(img: np.ndarray, name: str):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    buf.seek(0)
    buf.name = name
    return buf


class OpenAIBackend(Backend):
    name = "openai"

    def __init__(self, model: str | None = None, quality: str = "high", retries: int = 3):
        from openai import OpenAI

        self.model = model or os.environ.get("REALSIM_OPENAI_MODEL", "gpt-image-2.5-sunburst")
        self.client = OpenAI()                     # OPENAI_API_KEY
        self.quality = quality
        self.retries = retries

    def enhance(self, frame, references, prompt=PROMPT):
        h, w = frame.shape[:2]
        size = "1536x1024" if w > h * 1.2 else "1024x1536" if h > w * 1.2 else "1024x1024"
        images = [_png(frame, "frame.png")] + [_png(r, f"ref{i}.png") for i, r in enumerate(references)]
        for attempt in range(self.retries):
            try:
                result = self.client.images.edit(model=self.model, image=images, prompt=prompt, size=size,
                                                 quality=self.quality)
                img = Image.open(io.BytesIO(base64.b64decode(result.data[0].b64_json))).convert("RGB")
                return np.asarray(img.resize((w, h), Image.LANCZOS))
            except Exception:
                if attempt == self.retries - 1:
                    raise
                time.sleep(2 ** attempt)
                for im in images:
                    im.seek(0)
        raise RuntimeError("unreachable")

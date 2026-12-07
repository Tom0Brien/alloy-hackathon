"""Gemini native image generation/editing (Nano Banana family), via google-genai."""

from __future__ import annotations

import io
import os
import time

import numpy as np
from PIL import Image

from realsim.enhance.backends.base import PROMPT, Backend


def _aspect(w: int, h: int) -> str:
    options = {"1:1": 1, "4:3": 4 / 3, "3:4": 3 / 4, "16:9": 16 / 9, "9:16": 9 / 16, "3:2": 1.5, "2:3": 2 / 3}
    return min(options, key=lambda k: abs(np.log(options[k] / (w / h))))


class GeminiBackend(Backend):
    name = "gemini"

    def __init__(self, model: str | None = None, retries: int = 3):
        from google import genai

        self.model = model or os.environ.get("REALSIM_GEMINI_MODEL", "gemini-3-pro-image")
        self.client = genai.Client()               # GEMINI_API_KEY / GOOGLE_API_KEY
        self.retries = retries

    def enhance(self, frame, references, prompt=PROMPT):
        from google.genai import types

        h, w = frame.shape[:2]
        contents = [prompt, Image.fromarray(frame)] + [Image.fromarray(r) for r in references]
        config = types.GenerateContentConfig(response_modalities=["IMAGE"],
                                             image_config=types.ImageConfig(aspect_ratio=_aspect(w, h)))
        for attempt in range(self.retries):
            try:
                resp = self.client.models.generate_content(model=self.model, contents=contents, config=config)
                for part in resp.candidates[0].content.parts:
                    if getattr(part, "inline_data", None) and part.inline_data.data:
                        img = Image.open(io.BytesIO(part.inline_data.data)).convert("RGB").resize((w, h), Image.LANCZOS)
                        return np.asarray(img)
                raise RuntimeError("no image in response")
            except Exception:
                if attempt == self.retries - 1:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError("unreachable")

"""Image-model backends for enhancement. Each takes the composited frame plus real reference photos.

- gemini:    Gemini image models ("Nano Banana"); default gemini-3-pro-image. Needs GEMINI_API_KEY.
- openai:    GPT Image edits; default gpt-image-2.5-sunburst (OpenAI's precise-editing model). Needs
             OPENAI_API_KEY.
- cosmos:    NVIDIA Cosmos Transfer (sim-to-real video world model, local GPU) through a command hook;
             temporally consistent by construction, conditioned on depth / segmentation / edges.
- classical: no model. Colour statistics transfer from the references; used in tests and as a floor.
Model ids change often; pass `model=` (or REALSIM_GEMINI_MODEL / REALSIM_OPENAI_MODEL) to override.
"""

from __future__ import annotations

import numpy as np

PROMPT = """\
Image 1 is a frame from a robot's onboard camera. It was rendered in a physics simulator of a real \
room: the background has been filled with real photographs of the room reprojected into this exact \
viewpoint, and the remaining areas come from a textured 3D reconstruction, so it has seams, blur, \
holes and flat lighting. The other images are real photographs of the same room from the original \
video.

Make image 1 look like a real photograph taken by a small robot camera at the same moment:
- keep the exact viewpoint, framing, perspective and every object's position, size and orientation;
- keep the robot arm and gripper exactly where and how they are (a white and grey Franka arm), with \
  realistic materials, and keep its shadow;
- use the real photographs as ground truth for what surfaces, textures and colours look like; repair \
  seams, holes, stretched or smeared texture and reconstruction noise;
- match the real photos' lighting, white balance, exposure, sensor noise and lens character;
- do not add, remove, move or restyle anything. Output only the image."""


class Backend:
    name = "base"
    temporal = False            # True if the backend handles a whole clip itself (no keyframing)

    def enhance(self, frame: np.ndarray, references: list[np.ndarray], prompt: str = PROMPT) -> np.ndarray:
        raise NotImplementedError


def get_backend(name: str, **kwargs) -> Backend:
    if name == "gemini":
        from realsim.enhance.backends.gemini import GeminiBackend
        return GeminiBackend(**kwargs)
    if name == "openai":
        from realsim.enhance.backends.openai_images import OpenAIBackend
        return OpenAIBackend(**kwargs)
    if name == "cosmos":
        from realsim.enhance.backends.cosmos import CosmosBackend
        return CosmosBackend(**kwargs)
    if name == "classical":
        from realsim.enhance.backends.classical import ClassicalBackend
        return ClassicalBackend(**kwargs)
    raise ValueError(f"unknown enhancement backend {name!r} (gemini, openai, cosmos, classical)")

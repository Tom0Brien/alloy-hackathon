"""realsim: phone video -> MuJoCo digital twin -> robot tasks -> photoreal onboard camera feeds."""

import os

# Headless rendering by default (servers, CI). Set MUJOCO_GL=glfw for an on-screen viewer.
os.environ.setdefault("MUJOCO_GL", "egl")

__version__ = "0.1.0"

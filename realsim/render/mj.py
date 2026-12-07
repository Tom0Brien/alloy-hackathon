"""MuJoCo rendering from arbitrary OpenCV camera poses: RGB, z-depth and per-body segmentation."""

from __future__ import annotations

import os

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402

from realsim.geometry import cam_pose_cv_to_mujoco, fovy_from_intrinsics  # noqa: E402


class ProbeRenderer:
    """Renders a model through its `probe` camera, moved to any pose with any vertical FOV."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, width: int, height: int,
                 camera: str = "probe"):
        self.model, self.data = model, data
        self.width, self.height = width, height
        self.cam = model.camera(camera).id
        self.renderer = mujoco.Renderer(model, height, width)
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = [1, 1, 1, 0, 0, 0]          # hide collision group 4

    def set_pose(self, cam_to_world: np.ndarray, K: np.ndarray) -> None:
        pos, quat = cam_pose_cv_to_mujoco(cam_to_world)
        self.model.cam_pos[self.cam] = pos
        self.model.cam_quat[self.cam] = quat
        self.model.cam_fovy[self.cam] = fovy_from_intrinsics(K, self.height)
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)

    def rgb(self, camera: int | str | None = None) -> np.ndarray:
        self.renderer.update_scene(self.data, camera=self.cam if camera is None else camera, scene_option=self.option)
        return self.renderer.render().copy()

    def depth(self, camera: int | str | None = None) -> np.ndarray:
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera=self.cam if camera is None else camera, scene_option=self.option)
        out = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        return out

    def body_ids(self, camera: int | str | None = None) -> np.ndarray:
        """Per-pixel body id (-1 = nothing)."""
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera=self.cam if camera is None else camera, scene_option=self.option)
        seg = self.renderer.render().copy()
        self.renderer.disable_segmentation_rendering()
        geom = seg[..., 0]
        out = np.full(geom.shape, -1, np.int32)
        is_geom = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (geom >= 0)
        out[is_geom] = self.model.geom_bodyid[geom[is_geom]]
        return out

    def close(self) -> None:
        self.renderer.close()


def load_model(xml_path) -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data

"""Record onboard cameras during a rollout: RGB video + depth, segmentation and camera poses.

Depth, segmentation and exact per-frame camera pose are what the enhancement stage needs: depth and
pose reproject real video pixels into the robot's view, segmentation tells it which pixels are robot
(keep exact) and which are scene (make photoreal).
"""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

from realsim.geometry import intrinsics_from_fovy, mujoco_cam_to_cv
from realsim.project import write_json

CLASS_BACKGROUND, CLASS_ROBOT, CLASS_OBJECT0 = 0, 1, 2


class Recorder:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, cameras: list[str], out_dir: Path, fps: int = 30,
                 object_bodies: dict[str, int] | None = None, splat=None, shading_pass: bool = True):
        self.model, self.data = model, data
        self.cameras = cameras
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.period = 1.0 / fps
        self.next_t = 0.0
        self.renderers, self.writers, self.buffers = {}, {}, {}
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        # Same view without the robot (Menagerie robot visuals are geom group 2): the ratio of the two
        # renders is the robot's shadow/occlusion shading, which enhancement re-applies to real pixels.
        self.static_option = mujoco.MjvOption()
        self.static_option.geomgroup[:] = [1, 1, 0, 0, 0, 0]
        self.shading_pass = shading_pass
        self.splat = splat
        self.object_bodies = object_bodies or {}
        self.qpos: list[np.ndarray] = []           # full state per captured frame, for replay renders
        # body id -> semantic class (robot / each object / background)
        self.body_class = np.zeros(model.nbody, np.uint8)
        robot_root = [i for i in range(model.nbody) if model.body(i).name.startswith("robot/") or
                      model.body(i).name == "robot_mount"]
        for b in range(model.nbody):
            root = b
            while root != 0 and root not in robot_root:
                root = model.body_parentid[root]
            if root in robot_root:
                self.body_class[b] = CLASS_ROBOT
        self.legend = {"0": "background", "1": "robot"}
        for k, (name, bid) in enumerate((object_bodies or {}).items()):
            self.body_class[bid] = CLASS_OBJECT0 + k
            self.legend[str(CLASS_OBJECT0 + k)] = name
        for cam in cameras:
            cid = model.camera(cam).id
            w, h = model.cam_resolution[cid]
            self.renderers[cam] = mujoco.Renderer(model, int(h), int(w))
            self.writers[cam] = imageio.get_writer(self.out_dir / f"{cam.split('/')[-1]}.mp4", fps=fps, quality=8,
                                                   macro_block_size=8)
            self.buffers[cam] = {"depth": [], "seg": [], "cam_to_world": [], "t": [], "shade": []}
            if splat is not None:
                self.writers[cam + ":hybrid"] = imageio.get_writer(
                    self.out_dir / f"{cam.split('/')[-1]}_hybrid.mp4", fps=fps, quality=8, macro_block_size=8)

    def maybe_capture(self) -> None:
        if self.data.time + 1e-9 < self.next_t:
            return
        self.next_t += self.period
        self.qpos.append(self.data.qpos.copy())
        for cam, r in self.renderers.items():
            cid = self.model.camera(cam).id
            r.update_scene(self.data, camera=cid, scene_option=self.option)
            rgb = r.render()
            self.writers[cam].append_data(rgb)
            if self.shading_pass:
                r.update_scene(self.data, camera=cid, scene_option=self.static_option)
                static = r.render().astype(np.float32)
                ratio = (rgb.astype(np.float32).mean(2) + 4) / (static.mean(2) + 4)
                self.buffers[cam]["shade"].append(np.clip(ratio * 200, 0, 255).astype(np.uint8))
            r.enable_depth_rendering()
            r.update_scene(self.data, camera=cid, scene_option=self.option)
            depth = r.render()
            r.disable_depth_rendering()
            r.enable_segmentation_rendering()
            r.update_scene(self.data, camera=cid, scene_option=self.option)
            seg = r.render()
            r.disable_segmentation_rendering()
            geom = seg[..., 0]
            cls = np.zeros(geom.shape, np.uint8)
            ok = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (geom >= 0)
            cls[ok] = self.body_class[self.model.geom_bodyid[geom[ok]]]
            b = self.buffers[cam]
            b["depth"].append(np.minimum(depth, 60).astype(np.float16))
            b["seg"].append(cls)
            P = mujoco_cam_to_cv(self.data.cam_xpos[cid], self.data.cam_xmat[cid])
            b["cam_to_world"].append(P)
            b["t"].append(float(self.data.time))
            if self.splat is not None:
                from realsim.render.hybrid import composite
                h, w = depth.shape
                K = intrinsics_from_fovy(float(self.model.cam_fovy[cid]), w, h)
                poses = {oid: (self.data.xpos[bid].copy(), self.data.xmat[bid].reshape(3, 3).copy())
                         for oid, bid in self.object_bodies.items()}
                bg, bgd = self.splat.render(P, K, w, h, poses)
                self.writers[cam + ":hybrid"].append_data(composite(rgb, depth, cls, bg, bgd))

    def close(self) -> dict:
        out = {}
        for writer in self.writers.values():
            writer.close()
        for cam, r in self.renderers.items():
            r.close()
            cid = self.model.camera(cam).id
            w, h = (int(v) for v in self.model.cam_resolution[cid])
            K = intrinsics_from_fovy(float(self.model.cam_fovy[cid]), w, h)
            b = self.buffers[cam]
            short = cam.split("/")[-1]
            extra = {"shade": np.stack(b["shade"])} if b["shade"] else {}
            np.savez_compressed(self.out_dir / f"{short}.npz", depth=np.stack(b["depth"]), seg=np.stack(b["seg"]),
                                cam_to_world=np.stack(b["cam_to_world"]), t=np.array(b["t"]), K=K, **extra)
            out[short] = {"video": f"{short}.mp4", "frames": len(b["t"]), "resolution": [w, h]}
        np.save(self.out_dir / "qpos.npy", np.stack(self.qpos).astype(np.float32))
        write_json(self.out_dir / "cameras.json", {"cameras": out, "classes": self.legend, "fps": self.fps})
        return out

"""A synthetic "phone video" of a known tabletop scene, for end-to-end tests without a GPU.

It writes a ground-truth MJCF world with procedural textures, renders a hand-held-looking orbit around
the table to an mp4, and stores the true camera trajectory in a sidecar. The oracle reconstruction
backend reads the sidecar, so every stage after reconstruction runs on realistic data whose answer
we know (object sizes, poses, table height).
"""

from __future__ import annotations

import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from realsim.geometry import cam_pose_cv_to_mujoco, intrinsics_from_fovy, look_at
from realsim.project import write_json

os.environ.setdefault("MUJOCO_GL", "egl")

TABLE = {"center": (0.0, 0.0), "size": (1.20, 0.70), "height": 0.74, "thickness": 0.04}

# name, type, size (MuJoCo half-sizes), xy on table, yaw, material, graspable
OBJECTS = [
    ("cereal_box", "box", (0.095, 0.035, 0.14), (-0.38, 0.14), 0.25, "cereal", False),
    ("soda_can", "cylinder", (0.033, 0.061), (0.05, -0.12), 0.0, "can", True),
    ("wood_block", "box", (0.025, 0.025, 0.025), (0.28, 0.05), 0.6, "block", True),
    ("book", "box", (0.10, 0.075, 0.015), (-0.05, 0.20), -0.3, "book", False),
    ("mug", "cylinder", (0.04, 0.05), (0.35, -0.18), 0.0, "mug", True),
]


def _noise(h, w, scale, rng):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(rng.standard_normal((h, w)), scale)


def make_textures(out: Path, seed: int = 0) -> dict[str, Path]:
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    tex = {}

    h, w = 512, 512
    y, x = np.mgrid[0:h, 0:w]
    grain = np.sin((x + 25 * _noise(h, w, 30, rng)) * 0.09) * 0.5 + 0.5
    wood = np.stack([150 + 50 * grain, 100 + 35 * grain, 60 + 20 * grain], -1)
    wood += 8 * _noise(h, w, 2, rng)[..., None]
    tex["wood"] = wood

    tile = ((x // 128 + y // 128) % 2)[..., None] * np.array([18, 16, 14])
    floor = np.array([175, 170, 160]) - tile + 10 * _noise(h, w, 3, rng)[..., None]
    floor[(x % 128 < 3) | (y % 128 < 3)] = [120, 115, 110]
    tex["floor"] = floor

    tex["wall"] = np.array([215, 212, 200]) + 6 * _noise(h, w, 6, rng)[..., None]

    cereal = np.zeros((h, w, 3)) + [200, 60, 40]
    cereal[(y // 40) % 3 == 0] = [240, 200, 60]
    cereal[180:330, 120:390] = [250, 245, 235]
    cereal[220:290, 160:350] = [30, 90, 170]
    tex["cereal"] = cereal

    can = np.zeros((h, w, 3)) + [190, 20, 30]
    can[200:310] = [235, 235, 235]
    can[(y < 30) | (y > 482)] = [170, 170, 175]
    tex["can"] = can

    block = np.stack([200 + 30 * grain, 170 + 25 * grain, 110 + 20 * grain], -1)
    tex["block"] = block

    book = np.zeros((h, w, 3)) + [30, 70, 60]
    book[60:120, 60:450] = [220, 200, 140]
    tex["book"] = book

    tex["mug"] = np.zeros((h, w, 3)) + [40, 110, 200] + 10 * _noise(h, w, 4, rng)[..., None]

    paths = {}
    for name, img in tex.items():
        p = out / f"{name}.png"
        imageio.imwrite(p, np.clip(img, 0, 255).astype(np.uint8))
        paths[name] = p
    return paths


def world_xml(tex: dict[str, Path], seed: int = 0) -> str:
    cx, cy = TABLE["center"]
    sx, sy = TABLE["size"]
    top = TABLE["height"]
    th = TABLE["thickness"]
    leg = 0.03
    textures = "\n".join(
        f'<texture name="{k}" type="2d" file="{v}"/>' for k, v in tex.items())
    mats = "\n".join([
        '<material name="wood" texture="wood" texrepeat="2 1" texuniform="false" specular="0.2" shininess="0.3"/>',
        '<material name="floor" texture="floor" texrepeat="4 4" specular="0.05"/>',
        '<material name="wall" texture="wall" texrepeat="2 2" specular="0"/>',
        '<material name="cereal" texture="cereal" specular="0.1"/>',
        '<material name="can" texture="can" specular="0.6" shininess="0.8" reflectance="0.05"/>',
        '<material name="block" texture="block"/>',
        '<material name="book" texture="book"/>',
        '<material name="mug" texture="mug" specular="0.4" shininess="0.6"/>',
    ])
    legs = ""
    for i, (dx, dy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]):
        lx = cx + dx * (sx / 2 - 0.06)
        ly = cy + dy * (sy / 2 - 0.06)
        legs += (f'<geom name="leg{i}" type="box" size="{leg} {leg} {(top - th) / 2}" '
                 f'pos="{lx} {ly} {(top - th) / 2}" material="wood"/>\n')
    objs = ""
    for name, typ, size, (ox, oy), yaw, mat, _ in OBJECTS:
        hz = size[2] if typ == "box" else size[1]
        q = f"{np.cos(yaw / 2)} 0 0 {np.sin(yaw / 2)}"
        objs += (f'<body name="{name}" pos="{cx + ox} {cy + oy} {top + hz}" quat="{q}">'
                 f'<freejoint/><geom type="{typ}" size="{" ".join(map(str, size))}" material="{mat}" '
                 f'mass="0.2"/></body>\n')
        if name == "mug":
            objs = objs[:-8] + ('<geom type="box" size="0.008 0.012 0.03" pos="0.048 0 0" material="mug" '
                                'mass="0.01"/></body>\n')
    return f"""<mujoco model="synthetic_kitchen">
  <visual><global offwidth="1280" offheight="960"/><quality shadowsize="4096"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.3 0.3 0.3"/></visual>
  <asset>{textures}{mats}</asset>
  <worldbody>
    <light pos="1.2 -0.8 2.6" dir="-0.4 0.3 -1" diffuse="0.7 0.7 0.65" castshadow="true"/>
    <light pos="-1.5 1.0 2.4" dir="0.5 -0.3 -1" diffuse="0.25 0.25 0.3" castshadow="false"/>
    <geom name="floor" type="plane" size="6 6 0.1" material="floor"/>
    <geom name="wall_back" type="box" size="3 0.02 1.3" pos="0 1.9 1.3" material="wall"/>
    <geom name="wall_side" type="box" size="0.02 3 1.3" pos="-2.2 0 1.3" material="wall"/>
    <geom name="cabinet" type="box" size="0.3 0.25 0.45" pos="-1.6 1.4 0.45" material="wood"/>
    <geom name="tabletop" type="box" size="{sx / 2} {sy / 2} {th / 2}" pos="{cx} {cy} {top - th / 2}" material="wood"/>
    {legs}
    {objs}
  </worldbody>
</mujoco>"""


def orbit_trajectory(n: int, seed: int = 0) -> np.ndarray:
    """Hand-held-looking 220 degree arc around the table, with height bob and look-at jitter."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    ang = np.deg2rad(-150 + 220 * t)
    radius = 1.25 + 0.08 * np.sin(2 * np.pi * t * 1.5)
    height = 1.45 + 0.12 * np.sin(2 * np.pi * t * 2.3)
    poses = []
    jitter = np.cumsum(rng.normal(0, 0.004, (n, 3)), axis=0)
    for i in range(n):
        eye = np.array([radius[i] * np.cos(ang[i]), radius[i] * np.sin(ang[i]) - 0.1, height[i]])
        target = np.array([0.0, 0.0, TABLE["height"]]) + jitter[i]
        poses.append(look_at(eye, target))
    return np.stack(poses)


def make_capture(out_dir: Path, n_frames: int = 180, width: int = 640, height: int = 480,
                 fovy: float = 55.0, fps: int = 30, seed: int = 0) -> Path:
    import mujoco

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tex = make_textures(out_dir / "textures", seed)
    xml = world_xml(tex, seed)
    xml_path = out_dir / "ground_truth.xml"
    xml_path.write_text(xml)

    model = mujoco.MjModel.from_xml_string(_with_probe_camera(xml, fovy))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height, width)
    cam = model.camera("probe").id

    poses = orbit_trajectory(n_frames, seed)
    video = out_dir / "capture.mp4"
    writer = imageio.get_writer(video, fps=fps, quality=8, macro_block_size=8)
    for P in poses:
        pos, quat = cam_pose_cv_to_mujoco(P)
        model.cam_pos[cam], model.cam_quat[cam] = pos, quat
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        writer.append_data(renderer.render())
    writer.close()
    renderer.close()

    K = intrinsics_from_fovy(fovy, width, height)
    np.savez(out_dir / "ground_truth.npz", cam_to_world=poses, K=K, width=width, height=height, fovy=fovy)
    truth = {"table": TABLE, "objects": [
        {"name": n, "type": t, "half_size": s, "xy": xy, "yaw": yaw, "graspable": g}
        for n, t, s, xy, yaw, _, g in OBJECTS]}
    write_json(out_dir / "ground_truth.json", truth)
    return video


def _with_probe_camera(xml: str, fovy: float) -> str:
    return xml.replace("<worldbody>", f'<worldbody><camera name="probe" mode="fixed" fovy="{fovy}"/>', 1)

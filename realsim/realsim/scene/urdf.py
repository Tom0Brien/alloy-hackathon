"""SceneSpec -> URDF: one file per object plus a scene URDF that places them all.

URDF is the interchange format (ROS, PyBullet, Isaac, Genesis, Drake all read it). It cannot express
MuJoCo materials or lights, so textures ride along as OBJ files with their PNG next to them, and the
MJCF writer stays the format used for simulation here. Dynamic objects get a `floating` joint, which
MuJoCo's URDF importer turns into a free joint; `validate` compiles the scene URDF in MuJoCo to keep
the two formats consistent.
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np
from scipy.spatial.transform import Rotation

from realsim.scene.spec import Geom, ObjectSpec, SceneSpec


def _rpy(quat) -> str:
    w, x, y, z = quat
    return " ".join(f"{a:.6g}" for a in Rotation.from_quat([x, y, z, w]).as_euler("xyz"))


def _xyz(v) -> str:
    return " ".join(f"{float(a):.6g}" for a in v)


def _geometry(g: Geom, rel: str) -> str:
    if g.type == "box":
        return f'<box size="{_xyz(np.array(g.size) * 2)}"/>'
    if g.type == "cylinder":
        return f'<cylinder radius="{g.size[0]:.6g}" length="{2 * g.size[1]:.6g}"/>'
    if g.type == "sphere":
        return f'<sphere radius="{g.size[0]:.6g}"/>'
    if g.type == "capsule":      # URDF has no capsule; ROS 2 tools accept it, MuJoCo does too
        return f'<capsule radius="{g.size[0]:.6g}" length="{2 * g.size[1]:.6g}"/>'
    if g.type == "mesh":
        return f"<mesh filename={quoteattr(rel + g.mesh)}/>"
    if g.type == "plane":
        return f'<box size="{2 * g.size[0]:.6g} {2 * g.size[1]:.6g} 0.002"/>'
    raise ValueError(g.type)


def link_xml(obj: ObjectSpec, rel: str = "../") -> str:
    parts = [f'  <link name="{obj.id}">']
    if obj.role == "dynamic":
        m = obj.mass or 0.2
        e = np.maximum(obj.half_extents(), 0.005) * 2
        I = m / 12 * np.array([e[1] ** 2 + e[2] ** 2, e[0] ** 2 + e[2] ** 2, e[0] ** 2 + e[1] ** 2])
        parts.append(f'    <inertial><origin xyz="0 0 0"/><mass value="{m:.6g}"/>'
                     f'<inertia ixx="{I[0]:.6g}" iyy="{I[1]:.6g}" izz="{I[2]:.6g}" ixy="0" ixz="0" iyz="0"/></inertial>')
    for k, mesh in enumerate(obj.visual.meshes):
        parts.append(f'    <visual name="{obj.id}_visual{k}"><geometry><mesh filename={quoteattr(rel + mesh)}/>'
                     f"</geometry></visual>")
    for k, g in enumerate(obj.collision):
        parts.append(f'    <collision name="{obj.id}_col{k}"><origin xyz="{_xyz(g.pos)}" rpy="{_rpy(g.quat)}"/>'
                     f"<geometry>{_geometry(g, rel)}</geometry></collision>")
    parts.append("  </link>")
    return "\n".join(parts)


def object_urdf(obj: ObjectSpec) -> str:
    return f'<?xml version="1.0"?>\n<robot name="{obj.id}">\n{link_xml(obj)}\n</robot>\n'


def scene_urdf(spec: SceneSpec) -> str:
    out = [f'<?xml version="1.0"?>\n<robot name="{spec.name}">',
           '  <mujoco><compiler fusestatic="false" discardvisual="false" strippath="false"/></mujoco>',
           '  <link name="world"/>']
    bg = spec.background.model_copy(deep=True)
    bg.collision = [g for g in bg.collision if g.type != "plane"]     # floor is the world's ground
    out.append(link_xml(bg))
    out.append(f'  <joint name="{bg.id}_fixed" type="fixed"><parent link="world"/><child link="{bg.id}"/></joint>')
    for obj in spec.objects:
        out.append(link_xml(obj))
        jtype = "floating" if obj.role == "dynamic" else "fixed"
        out.append(f'  <joint name="{obj.id}_joint" type="{jtype}"><parent link="world"/><child link="{obj.id}"/>'
                   f'<origin xyz="{_xyz(obj.pos)}" rpy="{_rpy(obj.quat)}"/></joint>')
    out.append("</robot>\n")
    return "\n".join(out)


def write_urdf(spec: SceneSpec, scene_dir: Path) -> Path:
    urdf_dir = Path(scene_dir) / "urdf"
    urdf_dir.mkdir(exist_ok=True)
    for stale in urdf_dir.glob("*.urdf"):
        stale.unlink()
    for obj in spec.objects:
        (urdf_dir / f"{obj.id}.urdf").write_text(object_urdf(obj))
    path = urdf_dir / "scene.urdf"
    path.write_text(scene_urdf(spec))
    return path

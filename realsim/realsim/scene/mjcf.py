"""SceneSpec -> MJCF.

Visual and collision geometry are separate geoms: visuals are photo-textured meshes in group 1 that
never collide, collisions are primitives / convex parts in group 4 (hidden in renders). Photo
textures already contain the real lighting, so their materials are mostly emissive and only a
fraction of the shading comes from MuJoCo lights; that keeps them looking like the video while still
letting the robot cast shadows onto them.
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np

from realsim.scene.spec import Geom, ObjectSpec, SceneSpec

VISUAL_GROUP = 1
COLLISION_GROUP = 4


def _f(values) -> str:
    return " ".join(f"{float(v):.6g}" for v in values)


def _geom_xml(g: Geom, name: str, obj: ObjectSpec, mesh_names: dict[str, str]) -> str:
    attrs = [f'name="{name}"', f'type="{g.type}"', f'pos="{_f(g.pos)}"', f'quat="{_f(g.quat)}"',
             f'group="{COLLISION_GROUP}"', 'rgba="0.9 0.2 0.2 0.4"', f'friction="{_f(obj.friction)}"']
    if g.type == "mesh":
        attrs.append(f'mesh="{mesh_names[g.mesh]}"')
    else:
        attrs.append(f'size="{_f(g.size)}"')
    if obj.role == "dynamic":
        attrs += ['condim="4"', 'solref="0.004 1"', 'priority="1"']
    return f"<geom {' '.join(attrs)}/>"


def _inertial(obj: ObjectSpec) -> str:
    if obj.role != "dynamic":
        return ""
    m = obj.mass or 0.2
    e = np.maximum(obj.half_extents(), 0.005) * 2
    I = m / 12 * np.array([e[1] ** 2 + e[2] ** 2, e[0] ** 2 + e[2] ** 2, e[0] ** 2 + e[1] ** 2])
    com = np.zeros(3)
    if obj.collision:
        com = np.mean([g.pos for g in obj.collision], axis=0)
    return f'<inertial pos="{_f(com)}" mass="{m:.6g}" diaginertia="{_f(I)}"/>'


def build_mjcf(spec: SceneSpec, scene_dir: Path, extra_assets: str = "", extra_world: str = "",
               offscreen: tuple[int, int] = (1920, 1440)) -> str:
    assets, mesh_names = [], {}

    def mesh_asset(path: str, prefix: str) -> str:
        if path not in mesh_names:
            name = f"{prefix}_{len(mesh_names)}"
            mesh_names[path] = name
            # inertia="shell": visual meshes from photogrammetry are open surfaces, not solids.
            assets.append(f'<mesh name="{name}" file={quoteattr(path)} inertia="shell"/>')
        return mesh_names[path]

    materials: dict[tuple, str] = {}

    def material(tex: str, emission: float) -> str:
        """One texture + material per (file, emission): photogrammetry atlases are shared by many geoms."""
        key = (tex, emission)
        if key not in materials:
            k = len(materials)
            assets.append(f'<texture name="tex{k}" type="2d" file={quoteattr(tex)}/>')
            assets.append(f'<material name="mat{k}" texture="tex{k}" emission="{emission}" specular="0.05" '
                          f'shininess="0.1"/>')
            materials[key] = f"mat{k}"
        return materials[key]

    def visual_geoms(obj: ObjectSpec) -> list[str]:
        out = []
        for k, (mesh, tex) in enumerate(zip(obj.visual.meshes, obj.visual.textures)):
            mname = mesh_asset(mesh, f"{obj.id}_vis")
            emission = spec.baked_emission if obj.visual.baked_lighting else 0.0
            matname = material(tex, emission)
            out.append(f'<geom name="{obj.id}_visual{k}" type="mesh" mesh="{mname}" material="{matname}" '
                       f'contype="0" conaffinity="0" group="{VISUAL_GROUP}" mass="0"/>')
        if obj.visual.proxy:
            # No reconstruction texture (e.g. an agent-added object): draw its collision shape.
            for k, g in enumerate(obj.collision):
                if g.type == "mesh":
                    out.append(f'<geom name="{obj.id}_visual{k}" type="mesh" mesh="{mesh_asset(g.mesh, obj.id)}" '
                               f'pos="{_f(g.pos)}" quat="{_f(g.quat)}" rgba="{_f(obj.visual.rgba)}" contype="0" '
                               f'conaffinity="0" group="{VISUAL_GROUP}" mass="0"/>')
                else:
                    out.append(f'<geom name="{obj.id}_visual{k}" type="{g.type}" size="{_f(g.size)}" '
                               f'pos="{_f(g.pos)}" quat="{_f(g.quat)}" rgba="{_f(obj.visual.rgba)}" contype="0" '
                               f'conaffinity="0" group="{VISUAL_GROUP}" mass="0"/>')
        return out

    bodies = []
    bg = spec.background
    bg_geoms = visual_geoms(bg)
    for k, g in enumerate(bg.collision):
        if g.type == "plane":
            bg_geoms.append(f'<geom name="{bg.id}_col{k}" type="plane" size="{_f(g.size)} 0.1" pos="{_f(g.pos)}" '
                            f'quat="{_f(g.quat)}" group="{COLLISION_GROUP}" rgba="0.5 0.5 0.5 0" '
                            f'friction="{_f(bg.friction)}"/>')
        else:
            bg_geoms.append(_geom_xml(g, f"{bg.id}_col{k}", bg, mesh_names) if g.type != "mesh"
                            else _geom_xml(g, f"{bg.id}_col{k}", bg, {g.mesh: mesh_asset(g.mesh, bg.id)}))
    bodies.append(f'<body name="{bg.id}">\n      ' + "\n      ".join(bg_geoms) + "\n    </body>")

    for obj in spec.objects:
        geoms = visual_geoms(obj)
        for k, g in enumerate(obj.collision):
            if g.type == "mesh":
                mesh_asset(g.mesh, f"{obj.id}_col")
            geoms.append(_geom_xml(g, f"{obj.id}_col{k}", obj, mesh_names))
        joint = '<freejoint name="{}_joint"/>'.format(obj.id) if obj.role == "dynamic" else ""
        bodies.append(f'<body name="{obj.id}" pos="{_f(obj.pos)}" quat="{_f(obj.quat)}">\n      {joint}'
                      f'{_inertial(obj)}\n      ' + "\n      ".join(geoms) + "\n    </body>")

    lights = "\n    ".join(
        f'<light name="light{k}" pos="{_f(l.pos)}" dir="{_f(l.dir)}" diffuse="{_f(l.diffuse)}" '
        f'specular="0.1 0.1 0.1" castshadow="{"true" if l.castshadow else "false"}"/>'
        for k, l in enumerate(spec.lights))
    w, h = offscreen
    if spec.environment == "studio":
        # MuJoCo Menagerie's standard scene: gradient sky, checker ground plane with edge marks.
        sky = ('<texture name="sky" type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" '
               'width="512" height="3072"/>\n    <texture name="groundplane" type="2d" builtin="checker" '
               'mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" '
               'height="300"/>\n    <material name="groundplane" texture="groundplane" texuniform="true" '
               'texrepeat="5 5" reflectance="0.2" emission="0.5"/>')
        extra_world = ('<geom name="floor" type="plane" size="0 0 0.05" material="groundplane" contype="0" '
                       f'conaffinity="0" group="{VISUAL_GROUP}"/>\n    ' + extra_world)
        haze = '\n    <rgba haze="0.15 0.25 0.35 1"/>'
    else:
        sky = (f'<texture name="sky" type="skybox" builtin="gradient" rgb1="{_f(spec.sky_top)}" '
               f'rgb2="{_f(spec.sky_bottom)}" width="256" height="256"/>')
        haze = ""
    return f"""<mujoco model={quoteattr(spec.name)}>
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{spec.timestep}" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <size memory="200M"/>
  <visual>
    <global offwidth="{w}" offheight="{h}"/>
    <quality shadowsize="4096" offsamples="8"/>
    <headlight ambient="0.04 0.04 0.04" diffuse="0.04 0.04 0.04" specular="0 0 0"/>
    <map znear="0.001" zfar="60"/>{haze}
  </visual>
  <asset>
    {sky}
    {chr(10).join("    " + a for a in assets).strip()}
    {extra_assets}
  </asset>
  <worldbody>
    {lights}
    <camera name="probe" mode="fixed" pos="0 -2 1.5" xyaxes="1 0 0 0 0.6 0.8" fovy="55"/>
    {chr(10).join("    " + b for b in bodies).strip()}
    {extra_world}
  </worldbody>
</mujoco>
"""


def write_mjcf(spec: SceneSpec, scene_dir: Path) -> Path:
    path = Path(scene_dir) / "scene.xml"
    path.write_text(build_mjcf(spec, scene_dir))
    return path

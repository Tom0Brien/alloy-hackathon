"""The scene spec: the single source of truth that the builder, the agent and the robot stage share.

URDF and MJCF are generated from it, never edited by hand, so every fix (by autofix, the agent or a
person) is one JSON edit that can be diffed, validated and rolled back.

Frames: world is metres, z up, floor at z = 0. An object's `pos`/`quat` is its body frame; geoms and
visual meshes are expressed in that body frame. Sizes follow MuJoCo: box = half extents,
cylinder/capsule = [radius, half length], sphere = [radius], plane = [half x, half y].
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

GeomType = Literal["box", "cylinder", "sphere", "capsule", "mesh", "plane"]
Role = Literal["dynamic", "static", "support"]


class Geom(BaseModel):
    type: GeomType
    size: list[float] = Field(default_factory=list)
    pos: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    quat: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    mesh: str | None = None            # path relative to the scene dir (collision meshes: convex parts)


class Visual(BaseModel):
    meshes: list[str] = Field(default_factory=list)     # textured OBJ files, relative to the scene dir
    textures: list[str] = Field(default_factory=list)   # one PNG per mesh
    rgba: list[float] = Field(default_factory=lambda: [0.7, 0.7, 0.7, 1.0])
    baked_lighting: bool = True        # textures already contain the real illumination
    proxy: bool = False                # draw the collision shapes in `rgba` (objects with no capture)


class ObjectSpec(BaseModel):
    id: str
    label: str = "object"
    role: Role = "dynamic"
    pos: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    quat: list[float] = Field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    visual: Visual = Field(default_factory=Visual)
    collision: list[Geom] = Field(default_factory=list)
    mass: float | None = None
    friction: list[float] = Field(default_factory=lambda: [1.0, 0.005, 0.0001])
    graspable: bool | None = None
    observed_points: str | None = None  # npy of observed surface points in the body frame
    supported_by: str | None = None     # id of the support it rests on
    confidence: float = 1.0
    source: Literal["recon", "agent", "user", "autofix"] = "recon"
    notes: str = ""

    def half_extents(self) -> np.ndarray:
        """Axis-aligned half extents of the collision geometry in the body frame (approximate)."""
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for g in self.collision:
            c = np.array(g.pos)
            if g.type == "box":
                e = np.abs(_quat_mat(g.quat)) @ np.array(g.size[:3])
            elif g.type in ("cylinder", "capsule"):
                r, h = g.size[0], g.size[1] + (g.size[0] if g.type == "capsule" else 0)
                e = np.abs(_quat_mat(g.quat)) @ np.array([r, r, h])
            elif g.type == "sphere":
                e = np.full(3, g.size[0])
            elif g.type == "mesh" and len(g.size) == 3:
                e = np.array(g.size)        # half extents recorded at build time
            else:
                continue
            lo, hi = np.minimum(lo, c - e), np.maximum(hi, c + e)
        if not np.isfinite(lo).all():
            return np.zeros(3)
        return (hi - lo) / 2


class Light(BaseModel):
    pos: list[float]
    dir: list[float]
    diffuse: list[float] = Field(default_factory=lambda: [0.35, 0.35, 0.35])
    castshadow: bool = True


class SceneSpec(BaseModel):
    name: str
    version: int = 0
    background: ObjectSpec
    objects: list[ObjectSpec] = Field(default_factory=list)
    lights: list[Light] = Field(default_factory=list)
    sky_top: list[float] = Field(default_factory=lambda: [0.8, 0.8, 0.8])     # unreconstructed backdrop
    sky_bottom: list[float] = Field(default_factory=lambda: [0.5, 0.5, 0.5])
    baked_emission: float = 0.78       # how much baked texture shows unlit; the rest comes from lights
    # "studio": a standard simulation environment (gradient sky, checker ground) around the captured
    # work area; "photo": the room box textured from the video (scene/backdrop.py).
    environment: str = "photo"
    timestep: float = 0.002
    history: list[str] = Field(default_factory=list)

    def get(self, obj_id: str) -> ObjectSpec:
        for o in self.objects:
            if o.id == obj_id:
                return o
        if self.background.id == obj_id:
            return self.background
        raise KeyError(obj_id)

    def supports(self) -> list[ObjectSpec]:
        return [o for o in self.objects if o.role == "support"]

    def dynamic(self) -> list[ObjectSpec]:
        return [o for o in self.objects if o.role == "dynamic"]

    def save(self, path: Path, note: str | None = None) -> None:
        if note:
            self.history.append(note)
        self.version += 1
        Path(path).write_text(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: Path) -> "SceneSpec":
        return cls.model_validate_json(Path(path).read_text())


def _quat_mat(q) -> np.ndarray:
    from realsim.geometry import quat_to_mat
    return quat_to_mat(q)

"""Run directory layout. Every stage reads and writes files here, so any stage can be re-run alone.

runs/<name>/
  input/            the source video
  frames/           selected keyframes + index.json
  recon/            recon.npz (poses, intrinsics, depth, confidence), points.ply, mesh.ply, colmap/
  splat/            optional Gaussian splat (splat.ply, objects.json)
  scene/            scene.json (source of truth), assets/, urdf/, scene.xml, report.json, renders/
  agent/            agent transcript and per-iteration snapshots
  tasks/<task>/     robot rollouts: <camera>.mp4, <camera>.npz (depth, seg, poses), result.json
  enhanced/<task>/  reference-guided photoreal videos
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Run:
    root: Path

    @classmethod
    def at(cls, root: str | Path) -> "Run":
        run = cls(Path(root).resolve())
        run.root.mkdir(parents=True, exist_ok=True)
        return run

    def dir(self, *parts: str) -> Path:
        path = self.root.joinpath(*parts)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def input(self) -> Path:
        return self.dir("input")

    @property
    def frames(self) -> Path:
        return self.dir("frames")

    @property
    def recon(self) -> Path:
        return self.dir("recon")

    @property
    def splat(self) -> Path:
        return self.dir("splat")

    @property
    def scene(self) -> Path:
        return self.dir("scene")

    @property
    def agent(self) -> Path:
        return self.dir("agent")

    def task(self, name: str) -> Path:
        return self.dir("tasks", name)

    def enhanced(self, name: str) -> Path:
        return self.dir("enhanced", name)

    @property
    def scene_json(self) -> Path:
        return self.scene / "scene.json"

    @property
    def recon_npz(self) -> Path:
        return self.recon / "recon.npz"


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=_json_default))
    tmp.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def _json_default(obj: Any) -> Any:
    import numpy as np

    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj)}")

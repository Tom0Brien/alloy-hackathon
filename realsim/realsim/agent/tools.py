"""Tools the scene agent uses. Plain functions (testable without a model) + MCP wrappers.

The agent never edits URDF/MJCF: it edits the SceneSpec (through these tools or by editing
scene/scene.json directly), and `validate` regenerates URDF + MJCF and re-runs every check. Every
change is versioned in the spec's history so a bad edit can be seen and reverted.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import numpy as np

from realsim.geometry import quat_to_mat, scale_intrinsics, yaw_quat
from realsim.project import Run, read_json
from realsim.recon.base import Reconstruction
from realsim.scene.build import write_outputs
from realsim.scene.spec import Geom, ObjectSpec, SceneSpec, Visual

EDITABLE = {"label", "role", "pos", "quat", "yaw", "mass", "friction", "graspable", "collision", "notes",
            "visual_rgba", "supported_by"}


class SceneTools:
    def __init__(self, run: Run):
        self.run = run
        self._recon: Reconstruction | None = None
        self.finished: dict | None = None

    @property
    def recon(self) -> Reconstruction:
        if self._recon is None:
            self._recon = Reconstruction.load(self.run.recon_npz)
        return self._recon

    def spec(self) -> SceneSpec:
        return SceneSpec.load(self.run.scene_json)

    # ---- read ----------------------------------------------------------------------------------
    def scene_summary(self) -> dict:
        spec = self.spec()
        report = read_json(self.run.scene / "report.json") if (self.run.scene / "report.json").exists() else {}
        objs = []
        for o in [spec.background] + spec.objects:
            objs.append({"id": o.id, "label": o.label, "role": o.role, "pos": np.round(o.pos, 4).tolist(),
                         "yaw_deg": round(float(np.rad2deg(2 * np.arctan2(o.quat[3], o.quat[0]))), 1),
                         "size_m": np.round(o.half_extents() * 2, 3).tolist(), "mass_kg": o.mass,
                         "graspable": o.graspable, "collision": [g.type for g in o.collision],
                         "friction": o.friction, "notes": o.notes})
        return {"version": spec.version, "objects": objs, "issues": report.get("issues", []),
                "visual": report.get("visual", {}).get("summary"),
                "silhouette_iou": report.get("visual", {}).get("objects"),
                "keyframes": self.recon.n, "history_tail": spec.history[-5:]}

    def render_compare(self, views: list[int] | None = None, width: int = 384,
                       show_collision: bool = False) -> tuple[bytes, dict]:
        """PNG grid: per view, reference frame | simulation render | abs difference."""
        import cv2

        from realsim.render.mj import ProbeRenderer, load_model

        recon = self.recon
        views = views or list(np.linspace(0, recon.n - 1, 4).round().astype(int))
        views = [int(np.clip(v, 0, recon.n - 1)) for v in views][:6]
        model, data = load_model(self.run.scene / "scene.xml")
        H0, W0 = recon.hw
        height = round(width * H0 / W0)
        r = ProbeRenderer(model, data, width, height)
        if show_collision:
            r.option.geomgroup[4] = 1
        rows, metrics = [], []
        for v in views:
            K = scale_intrinsics(recon.K[v], width / W0, height / H0)
            r.set_pose(recon.cam_to_world[v], K)
            sim = r.rgb()
            ref = cv2.resize(recon.images[v], (width, height), interpolation=cv2.INTER_AREA)
            diff = np.clip(np.abs(sim.astype(int) - ref.astype(int)).mean(2) * 3, 0, 255).astype(np.uint8)
            diff = cv2.applyColorMap(diff, cv2.COLORMAP_INFERNO)[..., ::-1]
            row = np.hstack([ref, sim, diff])
            cv2.putText(row, f"view {v}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            self._label_objects(row, v, K, width, height)
            rows.append(row)
            mse = np.mean((sim.astype(float) - ref.astype(float)) ** 2)
            metrics.append({"view": v, "psnr": round(float(10 * np.log10(255 ** 2 / max(mse, 1e-6))), 2)})
        r.close()
        return _png(np.vstack(rows)), {"views": metrics, "layout": "rows: reference | sim | |diff|"}

    def _label_objects(self, row, v, K, width, height):
        import cv2

        spec = self.spec()
        w2c = np.linalg.inv(self.recon.cam_to_world[v])
        for o in spec.objects:
            if o.role == "static" and o.label == "obstacle":
                continue
            pc = w2c[:3, :3] @ np.array(o.pos) + w2c[:3, 3]
            if pc[2] <= 0.05:
                continue
            u, vv = (pc[:2] / pc[2]) * np.diag(K)[:2] + K[:2, 2]
            if 0 <= u < width and 0 <= vv < height:
                for dx in (0, width):     # label both the reference and the sim panel
                    cv2.putText(row, o.id, (int(u) + dx, int(vv)), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                                (0, 255, 0), 1, cv2.LINE_AA)

    def view_object(self, object_id: str, n: int = 3, size: int = 224) -> bytes:
        """Close-up crops of one object from the keyframes that see it best (for naming it)."""
        import cv2

        spec = self.spec()
        o = spec.get(object_id)
        ext = max(o.half_extents().max(), 0.03)
        corners = np.array(o.pos) + np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1)
                                             for sz in (-1, 1)]) * ext * 1.6
        crops = []
        for i in range(self.recon.n):
            w2c = np.linalg.inv(self.recon.cam_to_world[i])
            pc = corners @ w2c[:3, :3].T + w2c[:3, 3]
            if (pc[:, 2] <= 0.05).any():
                continue
            K = self.recon.K[i]
            uv = pc[:, :2] / pc[:, 2:3] * np.diag(K)[:2] + K[:2, 2]
            H, W = self.recon.hw
            x0, y0 = np.floor(uv.min(0)).astype(int)
            x1, y1 = np.ceil(uv.max(0)).astype(int)
            if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
                continue
            crops.append(((x1 - x0) * (y1 - y0), i, self.recon.images[i][y0:y1, x0:x1]))
        crops.sort(key=lambda c: -c[0])
        picked = [cv2.resize(c[2], (size, size)) for c in crops[:: max(1, len(crops) // n)][:n]]
        if not picked:
            raise ValueError(f"{object_id} is not fully inside any keyframe")
        return _png(np.hstack(picked))

    # ---- write ---------------------------------------------------------------------------------
    def update_object(self, object_id: str, changes: dict) -> dict:
        unknown = set(changes) - EDITABLE
        if unknown:
            raise ValueError(f"cannot edit {sorted(unknown)}; editable: {sorted(EDITABLE)}")
        spec = self.spec()
        o = spec.get(object_id)
        changes = dict(changes)
        if "yaw" in changes:
            changes["quat"] = yaw_quat(np.deg2rad(float(changes.pop("yaw")))).tolist()
        if "collision" in changes:
            changes["collision"] = [Geom.model_validate(g) for g in changes["collision"]]
        if "visual_rgba" in changes:
            o.visual.rgba = list(changes.pop("visual_rgba"))
        for k, v in changes.items():
            setattr(o, k, v)
        ObjectSpec.model_validate(o.model_dump())
        o.source = "agent"
        spec.save(self.run.scene_json, note=f"agent: update {object_id} {sorted(changes)}")
        return {"ok": True, "version": spec.version}

    def add_object(self, obj: dict) -> dict:
        spec = self.spec()
        if any(o.id == obj.get("id") for o in spec.objects):
            raise ValueError(f"id {obj.get('id')} exists")
        if "yaw" in obj:
            obj["quat"] = yaw_quat(np.deg2rad(float(obj.pop("yaw")))).tolist()
        new = ObjectSpec.model_validate({**obj, "source": "agent"})
        if not new.visual.meshes:
            new.visual = Visual(rgba=new.visual.rgba, proxy=True, baked_lighting=False)
        if new.role == "dynamic" and new.mass is None:
            new.mass = float(np.clip(np.prod(new.half_extents() * 2) * 250, 0.02, 5))
        spec.objects.append(new)
        spec.save(self.run.scene_json, note=f"agent: add {new.id}")
        return {"ok": True, "version": spec.version}

    def remove_object(self, object_id: str) -> dict:
        spec = self.spec()
        before = len(spec.objects)
        spec.objects = [o for o in spec.objects if o.id != object_id]
        if len(spec.objects) == before:
            raise KeyError(object_id)
        spec.save(self.run.scene_json, note=f"agent: remove {object_id}")
        return {"ok": True, "version": spec.version}

    def update_scene(self, changes: dict) -> dict:
        allowed = {"lights", "baked_emission", "sky_top", "sky_bottom"}
        if set(changes) - allowed:
            raise ValueError(f"editable scene fields: {sorted(allowed)}")
        spec = self.spec()
        data = spec.model_dump()
        data.update(changes)
        spec = SceneSpec.model_validate(data)
        spec.save(self.run.scene_json, note=f"agent: scene {sorted(changes)}")
        return {"ok": True, "version": spec.version}

    def validate(self, render: bool = True) -> dict:
        from realsim.scene.validate import validate

        spec = self.spec()
        write_outputs(spec, self.run)
        rep = validate(self.run, render=render)
        return {"ok": rep.get("ok", False), "compile": rep.get("compile"), "issues": rep.get("issues", []),
                "visual": rep.get("visual", {}).get("summary"),
                "silhouette_iou": rep.get("visual", {}).get("objects"), "urdf": rep.get("urdf")}

    def finish(self, summary: str) -> dict:
        self.finished = {"summary": summary}
        return {"ok": True}


def _png(img: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG", optimize=True)
    return buf.getvalue()


# ---- MCP wrappers ------------------------------------------------------------------------------
def _text(data: Any) -> dict:
    return {"content": [{"type": "text", "text": json.dumps(data, indent=1, default=str)}]}


def _error(exc: Exception) -> dict:
    return {"content": [{"type": "text", "text": f"error: {exc}"}], "is_error": True}


def mcp_server(tools: SceneTools):
    from claude_agent_sdk import create_sdk_mcp_server, tool

    @tool("scene_summary", "Objects (id, label, role, pose, size, collision types, mass), current issues "
          "and fidelity metrics.", {})
    async def scene_summary(args):
        try:
            return _text(tools.scene_summary())
        except Exception as exc:
            return _error(exc)

    @tool("render_compare", "Render the simulation from keyframe camera poses next to the real video "
          "frames. Rows: reference | sim | |difference|, objects labelled by id. Use show_collision to "
          "overlay collision geometry in translucent red.",
          {"type": "object", "properties": {"views": {"type": "array", "items": {"type": "integer"}},
                                            "show_collision": {"type": "boolean"}}})
    async def render_compare(args):
        try:
            png, meta = tools.render_compare(args.get("views"), show_collision=bool(args.get("show_collision")))
            return {"content": [{"type": "text", "text": json.dumps(meta)},
                                {"type": "image", "data": base64.b64encode(png).decode(), "mimeType": "image/png"}]}
        except Exception as exc:
            return _error(exc)

    @tool("view_object", "Close-up crops of one object from the real video, to identify what it is.",
          {"object_id": str})
    async def view_object(args):
        try:
            png = tools.view_object(args["object_id"])
            return {"content": [{"type": "image", "data": base64.b64encode(png).decode(), "mimeType": "image/png"}]}
        except Exception as exc:
            return _error(exc)

    geom_schema = {"type": "object", "properties": {
        "type": {"enum": ["box", "cylinder", "sphere", "capsule", "mesh"]},
        "size": {"type": "array", "items": {"type": "number"}},
        "pos": {"type": "array", "items": {"type": "number"}},
        "quat": {"type": "array", "items": {"type": "number"}},
        "mesh": {"type": "string"}}, "required": ["type"]}

    @tool("update_object", "Edit one object. Editable: label, role (dynamic|static|support), pos [x,y,z] "
          "(body frame origin, world metres), yaw (degrees) or quat [w,x,y,z], mass (kg), friction "
          "[slide, torsion, roll], graspable, collision (list of geoms in the body frame; MuJoCo sizes: "
          "box half-extents, cylinder [radius, half-height]), notes, visual_rgba, supported_by.",
          {"type": "object", "properties": {"object_id": {"type": "string"},
                                            "changes": {"type": "object", "properties": {
                                                "collision": {"type": "array", "items": geom_schema}}}},
           "required": ["object_id", "changes"]})
    async def update_object(args):
        try:
            return _text(tools.update_object(args["object_id"], args["changes"]))
        except Exception as exc:
            return _error(exc)

    @tool("add_object", "Add an object the reconstruction missed (drawn as its collision shape). Fields as "
          "update_object plus a unique id.",
          {"type": "object", "properties": {"object": {"type": "object"}}, "required": ["object"]})
    async def add_object(args):
        try:
            return _text(tools.add_object(args["object"]))
        except Exception as exc:
            return _error(exc)

    @tool("remove_object", "Delete an object (e.g. a reconstruction artefact).", {"object_id": str})
    async def remove_object(args):
        try:
            return _text(tools.remove_object(args["object_id"]))
        except Exception as exc:
            return _error(exc)

    @tool("update_scene", "Edit scene-wide fields: lights (list of {pos, dir, diffuse, castshadow}), "
          "baked_emission (0-1, how much photo texture shows unlit), sky_top, sky_bottom (rgb 0-1).",
          {"type": "object", "properties": {"changes": {"type": "object"}}, "required": ["changes"]})
    async def update_scene(args):
        try:
            return _text(tools.update_scene(args["changes"]))
        except Exception as exc:
            return _error(exc)

    @tool("validate", "Regenerate URDF + MJCF from the spec and run every check: compile, interpenetration, "
          "settle test, mass, URDF consistency, collision coverage of observed points, and render "
          "fidelity (PSNR/SSIM/depth/silhouette IoU). Call after every batch of edits.",
          {"type": "object", "properties": {"render": {"type": "boolean"}}})
    async def validate(args):
        try:
            return _text(tools.validate(render=args.get("render", True)))
        except Exception as exc:
            return _error(exc)

    @tool("finish", "Call once the scene is physically valid and faithful. Summarise what you changed "
          "and anything a human should double-check.", {"summary": str})
    async def finish(args):
        return _text(tools.finish(args["summary"]))

    server = create_sdk_mcp_server("scene", "1.0.0", [scene_summary, render_compare, view_object, update_object,
                                                      add_object, remove_object, update_scene, validate, finish])
    names = ["scene_summary", "render_compare", "view_object", "update_object", "add_object", "remove_object",
             "update_scene", "validate", "finish"]
    return server, [f"mcp__scene__{n}" for n in names]


__all__ = ["SceneTools", "mcp_server", "Path", "quat_to_mat"]

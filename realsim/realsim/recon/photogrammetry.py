"""Photogrammetry backend: COLMAP SfM -> OpenMVS dense MVS -> mesh -> refine -> seam-levelled texture.

This is what makes a capture look like the real place. Single-image depth guesses cannot give a
consistent surface; multi-view stereo measures it from many frames, and OpenMVS's texturing picks
the best view per face, levels colour across seams and keeps the video's full resolution. Runs on
CPU (OpenMVS from conda-forge: `micromamba create -p tools/mvs -c conda-forge openmvs`).

Outputs, in the aligned metric frame (floor z = 0):
  recon/textured/scene.obj (+ atlas PNGs)   photo-textured mesh used directly as the scene's visuals
  recon/recon.npz                           keyframes with depth *rendered from the MVS mesh*, so
                                            alignment, validation and enhancement share one geometry
  recon/mesh_room.ply, mesh_work.ply        coloured meshes for segmentation (same as other backends)
"""

from __future__ import annotations

import copy
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import trimesh

from realsim.project import Run, write_json
from realsim.recon.base import Reconstruction


def openmvs_bin() -> Path:
    for cand in (os.environ.get("REALSIM_OPENMVS"), Path(__file__).resolve().parents[2] / "third_party" / "mvs" / "bin",
                 shutil.which("DensifyPointCloud") and Path(shutil.which("DensifyPointCloud")).parent):
        if cand and (Path(cand) / "DensifyPointCloud").exists():
            return Path(cand)
    raise FileNotFoundError("OpenMVS not found: install it (conda-forge `openmvs`) and set REALSIM_OPENMVS to its bin dir")


def _run(cmd: list[str], cwd: Path, log: str) -> None:
    with open(cwd / log, "w") as f:
        subprocess.run(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, check=True)


def run_openmvs(ws: Path, out: Path, threads: int = 0, densify_level: int = 0, refine: bool = False,
                texture_level: int = 0, max_texture: int = 4096, decimate: float = 0.5,
                max_resolution: int = 1440, number_views: int = 4) -> Path:
    """COLMAP undistorted workspace -> textured OBJ. Each step is skipped if its output exists."""
    b = openmvs_bin()
    out.mkdir(parents=True, exist_ok=True)
    t = ["--max-threads", str(threads)]
    if not (out / "scene.mvs").exists():
        _run([str(b / "InterfaceCOLMAP"), "-i", str(ws), "-o", "scene.mvs", "--image-folder", str(ws / "images")],
             out, "interface.log")
    if not (out / "scene_dense.mvs").exists():
        # Full resolution (capped at 1440 px) with 4 neighbour views: at half resolution the depth noise
        # on a desk filmed from ~1 m is about +-1 cm, as tall as a laptop's keyboard, and small objects
        # fall apart. This setting took 79 min on 2 CPU cores for 120 frames (minutes on a GPU build);
        # densify_level=1 is the quick preview (20 min). --roi-border keeps the room context.
        _run([str(b / "DensifyPointCloud"), "scene.mvs", "--resolution-level", str(densify_level),
              "--max-resolution", str(max_resolution), "--number-views", str(number_views),
              "--roi-border", "150", *t], out, "densify.log")
    # RefineMesh is off by default: on CPU it decimates to its working resolution first (786k -> 120k
    # faces here), which costs more detail than the photometric refinement gains.
    # OpenMVS >= 2.x keeps meshes in separate .ply files next to the scene; later tools take -m.
    if not (out / "scene_dense_mesh.ply").exists():
        _run([str(b / "ReconstructMesh"), "scene_dense.mvs", "-o", "scene_dense_mesh.ply", "--remove-spurious", "30",
              "--close-holes", "30", *t], out, "mesh.log")
    mesh = "scene_dense_mesh.ply"
    if refine:
        if not (out / "scene_dense_mesh_refine.ply").exists():
            _run([str(b / "RefineMesh"), "scene_dense.mvs", "-m", mesh, "-o", "scene_dense_mesh_refine.ply",
                  "--resolution-level", "2", "--scales", "1", "--max-face-area", "32", *t], out, "refine.log")
        mesh = "scene_dense_mesh_refine.ply"
    stem = "scene_textured"
    if not (out / f"{stem}.obj").exists():
        # Seam levelling is off: in the conda-forge OpenMVS 2.4 CPU build both global and local levelling
        # zero the texels inside every face (atlas patches come out black). Exposure differences between
        # views are small for a phone video and are handled downstream.
        _run([str(b / "TextureMesh"), "scene_dense.mvs", "-m", mesh, "-o", f"{stem}.obj", "--export-type", "obj",
              "--resolution-level", str(texture_level), "--max-texture-size", str(max_texture),
              "--global-seam-leveling", "0", "--local-seam-leveling", "0", "--decimate", str(decimate), *t],
             out, "texture.log")
    return out / f"{stem}.obj"


class TexturedPart:
    """Mesh with per-face-corner UVs (OBJ keeps separate position and UV indices; collapsing them to one
    UV per vertex scrambles the texture at every seam)."""

    def __init__(self, vertices, faces, corner_uv, image):
        self.vertices = np.asarray(vertices, np.float64)
        self.faces = np.asarray(faces, np.int64)
        self.corner_uv = np.asarray(corner_uv, np.float32)        # (F, 3, 2)
        self.image = image                                      # PIL image or None


def load_textured(path: Path) -> list[TexturedPart]:
    """Parse OpenMVS's OBJ directly: one part per material (texture page)."""
    from PIL import Image

    path = Path(path)
    mtl_maps, current = {}, None
    V, VT, groups = [], [], {}
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            V.append(line.split()[1:4])
        elif line.startswith("vt "):
            VT.append(line.split()[1:3])
        elif line.startswith("usemtl"):
            current = line.split()[1]
        elif line.startswith("f "):
            corners = [c.split("/") for c in line.split()[1:4]]
            groups.setdefault(current, []).append([(int(c[0]) - 1, int(c[1]) - 1 if len(c) > 1 and c[1] else -1)
                                                   for c in corners])
        elif line.startswith("mtllib"):
            mtl = path.parent / line.split(maxsplit=1)[1].strip()
            name = None
            for ml in mtl.read_text().splitlines():
                if ml.startswith("newmtl"):
                    name = ml.split()[1]
                elif ml.strip().startswith("map_Kd") and name:
                    mtl_maps[name] = path.parent / ml.split(maxsplit=1)[1].strip()
    V = np.array(V, np.float64)
    VT = np.array(VT, np.float32) if VT else np.zeros((1, 2), np.float32)
    parts = []
    for mat, faces in groups.items():
        f = np.array(faces)                                     # (F, 3, 2): vertex idx, uv idx
        image = Image.open(mtl_maps[mat]).convert("RGB") if mat in mtl_maps else None
        parts.append(TexturedPart(V, f[..., 0],
                                  VT[np.clip(f[..., 1], 0, len(VT) - 1)], image))
    return parts


def render_depths(parts: list[trimesh.Trimesh], K: np.ndarray, poses: np.ndarray, hw: tuple[int, int],
                  max_faces: int = 600_000) -> np.ndarray:
    """z-depth of the MVS mesh seen from each camera (MuJoCo offscreen renderer)."""
    import mujoco

    from realsim.geometry import cam_pose_cv_to_mujoco, fovy_from_intrinsics
    from realsim.scene.texture import write_obj

    mesh = trimesh.util.concatenate([trimesh.Trimesh(p.vertices, p.faces, process=False) for p in parts])
    mesh.remove_unreferenced_vertices()
    if len(mesh.faces) > max_faces:
        mesh = mesh.simplify_quadric_decimation(face_count=max_faces)
    tmp = Path("/tmp/realsim_depth_mesh.obj")
    write_obj(tmp, mesh.vertices, mesh.faces)
    H, W = hw
    xml = f"""<mujoco><visual><global offwidth="{W}" offheight="{H}"/><map znear="0.001" zfar="200"/></visual>
      <asset><mesh name="m" file="{tmp}" inertia="shell"/></asset>
      <worldbody><camera name="c" fovy="45"/><geom type="mesh" mesh="m" contype="0" conaffinity="0"/></worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    r = mujoco.Renderer(model, H, W)
    r.enable_depth_rendering()
    out = np.zeros((len(poses), H, W), np.float32)
    for i, P in enumerate(poses):
        pos, quat = cam_pose_cv_to_mujoco(P)
        model.cam_pos[0], model.cam_quat[0] = pos, quat
        model.cam_fovy[0] = fovy_from_intrinsics(K[i], H)
        mujoco.mj_forward(model, data)
        r.update_scene(data, camera=0)
        d = r.render()
        out[i] = np.where(d < 150, d, 0)
    r.close()
    return out


def _colored(parts: list[TexturedPart]) -> trimesh.Trimesh:
    """Merge texture pages into one mesh with vertex colours sampled from the texture (for segmentation)."""
    meshes = []
    for p in parts:
        colors = np.full((len(p.vertices), 4), 160, np.uint8)
        if p.image is not None:
            img = np.asarray(p.image)
            h, w = img.shape[:2]
            uv = p.corner_uv.reshape(-1, 2)
            px = np.clip((uv[:, 0] * (w - 1)).astype(int), 0, w - 1)
            py = np.clip(((1 - uv[:, 1]) * (h - 1)).astype(int), 0, h - 1)
            c = img[py, px].astype(np.float64)
            acc = np.zeros((len(p.vertices), 3))
            cnt = np.zeros(len(p.vertices))
            np.add.at(acc, p.faces.reshape(-1), c)
            np.add.at(cnt, p.faces.reshape(-1), 1)
            seen = cnt > 0
            colors[seen, :3] = (acc[seen] / cnt[seen, None]).astype(np.uint8)
        m = trimesh.Trimesh(p.vertices, p.faces, vertex_colors=colors, process=False)
        m.remove_unreferenced_vertices()
        meshes.append(m)
    return trimesh.util.concatenate(meshes)


def _cached_detections(run: Run, recon) -> list:
    """YOLO masks on every second keyframe, cached (they do not depend on the alignment)."""
    import pickle

    path = run.recon / "detections_s2.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    try:
        from realsim.recon.instances import detect

        dets = detect(recon, conf=0.3, stride=2)
    except ImportError:                      # ultralytics not installed: no instances, no scale check
        return []
    path.write_bytes(pickle.dumps(dets))
    return dets


def reconstruct_photogrammetry(run: Run, video: Path | None = None, max_frames: int = 120,
                               table_height: float | None = None, scale: float | None = None,
                               threads: int = 0, refine: bool = False, recon_side: int = 1024) -> dict:
    import pycolmap

    from realsim.geometry import homogeneous, scale_intrinsics, transform_points
    from realsim.ingest.frames import select_keyframes
    from realsim.recon.align import align
    from realsim.recon.sfm import run_sfm, undistort

    if video is not None or not any(run.frames.glob("*.jpg")):
        select_keyframes(video, run, max_frames=max_frames, max_side=1920, min_change=1.0)
    names = sorted(p.name for p in run.frames.glob("*.jpg"))
    sfm_dir = run.recon / "sfm"
    ws = run.recon / "mvs_ws"
    if not (ws / "sparse" / "images.txt").exists():
        rec = run_sfm(run.frames, sfm_dir, names)
        undistort(sfm_dir / "sparse", run.frames, ws)
        model = pycolmap.Reconstruction(ws / "sparse")
        for f in (ws / "sparse").iterdir():
            f.unlink()
        model.write_text(ws / "sparse")
    obj = run_openmvs(ws, run.recon / "mvs", threads=threads, refine=refine)

    # Keyframes as a Reconstruction (undistorted pinhole images), downscaled for the in-memory arrays.
    model = pycolmap.Reconstruction(ws / "sparse")
    images, Ks, poses, frame_files = [], [], [], []
    for im in sorted(model.images.values(), key=lambda im: im.name):
        rgb = cv2.cvtColor(cv2.imread(str(ws / "images" / im.name)), cv2.COLOR_BGR2RGB)
        h0, w0 = rgb.shape[:2]
        s = min(1.0, recon_side / max(h0, w0))
        rgb = cv2.resize(rgb, (round(w0 * s), round(h0 * s)), interpolation=cv2.INTER_AREA)
        cam = model.cameras[im.camera_id]
        Ks.append(scale_intrinsics(cam.calibration_matrix(), rgb.shape[1] / w0, rgb.shape[0] / h0))
        T = np.eye(4)
        T[:3, :] = im.cam_from_world().matrix()
        poses.append(np.linalg.inv(T))
        images.append(rgb)
        frame_files.append(im.name)
    hw = images[0].shape[:2]
    images = [cv2.resize(i, (hw[1], hw[0])) if i.shape[:2] != hw else i for i in images]
    parts = load_textured(obj)
    depth = render_depths(parts, np.stack(Ks), np.stack(poses), hw)
    recon = Reconstruction(images=np.stack(images), K=np.stack(Ks), cam_to_world=np.stack(poses), depth=depth,
                           conf=(depth > 0).astype(np.float32), frame_files=frame_files, metric=False,
                           backend="photogrammetry")

    raw = copy.deepcopy(recon)
    try:
        al = align(recon, table_height=table_height, known_scale=scale)
    except RuntimeError:
        # No floor in view to scale by: start from a handheld-camera prior (the phone ~0.7 m above
        # the work surface); the object-size check below then measures the scale properly.
        al1 = align(recon, known_scale=1.0)
        cam_h = float(np.median((recon.cam_to_world[:, :3, 3] @ al1.transform[:3, :3].T)[:, 2]
                                + al1.transform[2, 3])) - al1.work_surface_height
        al = align(recon, table_height=table_height, known_scale=0.7 / max(cam_h, 1e-6))
        al.notes.append("no floor in view: provisional scale from camera height above the surface")
    recon.apply_similarity(al.transform, al.scale)
    # Check the scale against the objects in the scene (laptops, phones, bottles, mice, cans): the
    # table-height rule silently mistakes chair seats for the floor. Detections are scale-free and
    # are reused for the instance lifting below.
    dets = _cached_detections(run, recon)
    scale_report = None
    if scale is None and dets:
        from realsim.recon.metric import estimate_scale_correction

        scale_report = estimate_scale_correction(recon, dets, 2, al.work_surface_height)
        corr = scale_report.get("correction")
        lo, hi = scale_report["camera_check_correction_range"]
        if corr and abs(np.log(corr)) > np.log(1.15) and lo * 0.8 <= corr <= hi * 1.25:
            recon = raw
            al = align(recon, table_height=table_height or 0.74, known_scale=al.scale * corr)
            al.notes.append(f"scale corrected x{corr:.3f} from object sizes ({scale_report['votes']} votes)")
            recon.apply_similarity(al.transform, al.scale)
            scale_report["applied"] = True
        elif corr:
            scale_report["applied"] = False
    recon.save(run.recon_npz)
    write_json(run.recon / "alignment.json", {**al.to_json(), "scale_check": scale_report})

    # Same similarity for the textured mesh; write it (with its atlases) into recon/textured/.
    T = al.transform @ homogeneous(np.eye(3) * al.scale, np.zeros(3))
    out_dir = run.recon / "textured"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir()
    pages = []
    for k, p in enumerate(parts):
        used, inv = np.unique(p.faces, return_inverse=True)
        v = transform_points(T, p.vertices[used])
        tex = f"page{k}.png"
        if p.image is not None:
            p.image.save(out_dir / tex)
        np.savez_compressed(out_dir / f"page{k}.npz", vertices=v.astype(np.float32),
                            faces=inv.reshape(-1, 3).astype(np.int32), corner_uv=p.corner_uv.astype(np.float32))
        pages.append({"mesh": f"page{k}.npz", "texture": tex if p.image is not None else None,
                      "faces": int(len(p.faces))})
    write_json(out_dir / "pages.json", {"pages": pages})

    coloured = _colored(parts)
    coloured.vertices = transform_points(T, coloured.vertices)
    rect = al.work_surface_rect
    h = al.work_surface_height
    c = coloured.triangles_center
    room = coloured.submesh([np.flatnonzero(np.linalg.norm(c[:, :2], axis=1) < 4.0)], append=True)
    margin = 0.12
    near = (np.abs(c[:, 0]) < rect["size"][0] / 2 + margin) & (np.abs(c[:, 1]) < rect["size"][1] / 2 + margin) & \
        (c[:, 2] > h - 0.06) & (c[:, 2] < h + 0.6)
    work = coloured.submesh([np.flatnonzero(near)], append=True)
    room.export(run.recon / "mesh_room.ply")
    work.export(run.recon / "mesh_work.ply")
    # Semantic instances (YOLOv8-seg masks lifted onto the mesh) for object segmentation.
    n_inst = 0
    try:
        from realsim.recon.instances import detect, lift
        V = np.asarray(work.vertices)
        above = np.flatnonzero(V[:, 2] > h + 0.008)
        if not dets:
            raise ImportError
        inst = lift(recon, V[above], dets, stride=2, assoc_dist=0.04)
        found = [(i.label, i.score, i.views, V[above][i.vertex_ids], "mesh") for i in inst]
        # Mask tracking on the dense cloud (recon/instances.py: track_lift) gives whole objects -
        # a laptop with its keyboard, not a lid. Objects it cannot support (shiny cans with few
        # stereo points) keep their mesh-vertex instances.
        from realsim.recon.instances import track_lift
        from realsim.scene.refine import load_dense_cloud

        dense = load_dense_cloud(run)
        if dense is not None:
            from scipy.spatial import cKDTree

            Pd = dense["points"]
            Pd = Pd[(Pd[:, 2] > h - 0.005) & (Pd[:, 2] < h + 0.6)
                    & (np.abs(Pd[:, 0]) < rect["size"][0] / 2 + margin) & (np.abs(Pd[:, 1]) < rect["size"][1] / 2 + margin)]
            tracks = track_lift(recon, Pd, dets, stride=2)
            tracked = [(t.label, t.score, t.views, Pd[t.vertex_ids], "track") for t in tracks]
            if tracked:
                tree = cKDTree(np.concatenate([t[3] for t in tracked]))
                rest = [f for f in found if np.mean(tree.query(f[3])[0] < 0.02) < 0.5]
                found = tracked + rest
        np.savez_compressed(run.recon / "instances.npz", labels=np.array([f[0] for f in found]),
                            scores=np.array([f[1] for f in found]), views=np.array([f[2] for f in found]),
                            source=np.array([f[4] for f in found]),
                            **{f"points_{k}": f[3].astype(np.float32) for k, f in enumerate(found)})
        n_inst = len(found)
    except ImportError:
        pass
    stats = {"instances": n_inst, "frames": len(images), "sfm_points": model.num_points3D(),
             "reprojection_error_px": float(model.compute_mean_reprojection_error()),
             "mesh_faces": int(sum(len(p.faces) for p in parts)), "texture_pages": len(parts),
             "scale": al.scale, "notes": al.notes}
    write_json(run.recon / "photogrammetry.json", stats)
    return stats

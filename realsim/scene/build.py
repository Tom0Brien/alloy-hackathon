"""Stage 2 runner: aligned reconstruction -> SceneSpec + textured assets + URDF + MJCF."""

from __future__ import annotations

import shutil

import numpy as np
import trimesh

from realsim.geometry import homogeneous, yaw_quat, quat_to_mat
from realsim.project import Run, read_json, write_json
from realsim.recon.base import Reconstruction
from realsim.scene import objects as om
from realsim.scene.mjcf import write_mjcf
from realsim.scene.segment import _in_rect, segment
from realsim.scene.spec import Geom, Light, ObjectSpec, SceneSpec, Visual
from realsim.scene.texture import bake
from realsim.scene.urdf import write_urdf


def _rect_box(rect: dict, z0: float, z1: float) -> Geom:
    return Geom(type="box", size=[rect["size"][0] / 2, rect["size"][1] / 2, (z1 - z0) / 2],
                pos=[rect["center"][0], rect["center"][1], (z0 + z1) / 2], quat=yaw_quat(rect["yaw"]).tolist())


def _patch_grid(rect: dict, z: float, color, cell: float = 0.01) -> trimesh.Trimesh:
    nx = max(2, int(np.ceil(rect["size"][0] / cell)) + 1)
    ny = max(2, int(np.ceil(rect["size"][1] / cell)) + 1)
    gx, gy = np.meshgrid(np.linspace(-rect["size"][0] / 2, rect["size"][0] / 2, nx),
                         np.linspace(-rect["size"][1] / 2, rect["size"][1] / 2, ny), indexing="ij")
    c, s = np.cos(rect["yaw"]), np.sin(rect["yaw"])
    x = rect["center"][0] + c * gx - s * gy
    y = rect["center"][1] + s * gx + c * gy
    verts = np.stack([x.ravel(), y.ravel(), np.full(x.size, z)], 1)
    idx = np.arange(nx * ny).reshape(nx, ny)
    a, b, cc, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    faces = np.concatenate([np.stack([a, b, cc], 1), np.stack([a, cc, d], 1)])
    return trimesh.Trimesh(verts, faces, vertex_colors=np.tile(np.append(color, 255), (len(verts), 1)),
                           process=False)


def _snap_to_plane(mesh: trimesh.Trimesh, z: float, tol: float, rect: dict | None) -> trimesh.Trimesh:
    if len(mesh.vertices) == 0:
        return mesh
    v = mesh.vertices.copy()
    near = np.abs(v[:, 2] - z) < tol
    if rect is not None:
        near &= _in_rect(v[:, :2], rect, 0.01)
    v[near, 2] = z
    out = trimesh.Trimesh(v, mesh.faces, process=False)
    if hasattr(mesh.visual, "vertex_colors") and len(mesh.visual.vertex_colors) == len(v):
        out.visual = trimesh.visual.ColorVisuals(out, vertex_colors=np.asarray(mesh.visual.vertex_colors))
    return out


def load_pages(run: Run) -> list[dict] | None:
    """Photogrammetry texture pages (recon/textured/), or None for the mesh-baking backends."""
    meta = run.recon / "textured" / "pages.json"
    if not meta.exists():
        return None
    pages = []
    for p in read_json(meta)["pages"]:
        z = np.load(run.recon / "textured" / p["mesh"])
        v, f = z["vertices"].astype(np.float64), z["faces"]
        pages.append({"v": v, "f": f, "cuv": z["corner_uv"], "texture": p["texture"], "centers": v[f].mean(1)})
    return pages


def _write_piece(out_obj, page: dict, faces_idx: np.ndarray, world_to_local=None) -> None:
    from realsim.scene.texture import write_obj

    f = page["f"][faces_idx]
    used, inv = np.unique(f, return_inverse=True)
    v = page["v"][used]
    if world_to_local is not None:
        v = v @ world_to_local[:3, :3].T + world_to_local[:3, 3]
    write_obj(out_obj, v, inv.reshape(-1, 3), page["cuv"][faces_idx].reshape(-1, 2), per_corner=True)


def _object_faces(page: dict, cl, h: float, top: float) -> np.ndarray:
    c = page["centers"]
    return _in_rect(c[:, :2], cl.rect, 0.015) & (c[:, 2] > h + 0.003) & (c[:, 2] < top + 0.02)


def build_scene(run: Run, name: str | None = None, use_coacd: bool = True, atlas: int = 2048,
                environment: str = "room") -> SceneSpec:
    recon = Reconstruction.load(run.recon_npz)
    al = read_json(run.recon / "alignment.json")
    room = trimesh.load(run.recon / "mesh_room.ply", process=False)
    work = trimesh.load(run.recon / "mesh_work.ply", process=False)
    assets = run.dir("scene", "assets")
    for stale in assets.glob("*"):
        stale.unlink()

    pages = load_pages(run)
    if pages is not None:
        for page in pages:
            if page["texture"]:
                shutil.copy(run.recon / "textured" / page["texture"], assets / page["texture"])
    # Photogrammetry meshes are accurate enough to see cables lying on the desk; seed objects above
    # cable height and merge less eagerly, or every cable-connected item becomes one object.
    seg_kw = {"seed_height": 0.04, "merge_dist": 0.006} if pages is not None else {}
    seg = segment(work, room, al["work_surface_rect"], al["work_surface_height"], **seg_kw)
    labels = [None] * len(seg.objects)
    detections = None
    if (run.recon / "detections_s2.pkl").exists():
        import pickle

        detections = pickle.loads((run.recon / "detections_s2.pkl").read_bytes())
    if (run.recon / "instances.npz").exists():
        from realsim.scene.segment import clusters_from_instances
        inst = clusters_from_instances(run.recon / "instances.npz", work, seg.surface_height)
        # Labelled instances replace geometric clusters they overlap; the remaining geometric clusters
        # (cables, chargers, paper piles) stay as static clutter.
        geo = []
        for cl in seg.objects:
            overlap = max((np.mean(_in_rect(cl.points[:, :2], ic.rect, 0.01)) for _, _, ic in inst), default=0)
            if overlap < 0.5:
                geo.append(cl)
        seg.objects = [ic for _, _, ic in inst] + geo
        labels = [lab for lab, _, _ in inst] + [None] * len(geo)
    h = seg.surface_height
    rect = seg.surface_rect
    log = {"segmentation_notes": seg.notes, "objects": []}

    # Support surface: top slab plus legs (or a solid block if none were seen).
    support_geoms = [_rect_box(rect, max(h - seg.surface_thickness, h * 0.5), h)]
    for leg in seg.legs:
        support_geoms.append(_rect_box(leg, 0.0, h - seg.surface_thickness))
    if not seg.legs and h - seg.surface_thickness > 0.05:
        inset = dict(rect, size=[max(0.05, rect["size"][0] - 0.1), max(0.05, rect["size"][1] - 0.1)])
        support_geoms.append(_rect_box(inset, 0.0, h - seg.surface_thickness))
    support = ObjectSpec(id="table", label="table", role="support", collision=support_geoms,
                         friction=[0.8, 0.005, 0.0001],
                         notes=f"top at {h:.3f} m, {len(seg.legs)} legs detected")

    objects: list[ObjectSpec] = [support]
    hull_centres: list[np.ndarray] = []
    pairs = []                     # (cluster, object spec) kept, for cutting objects out of the background
    centres = [np.asarray(cl.shape["center"] if getattr(cl, "shape", None) else cl.rect["center"], float)
               for cl in seg.objects]
    # Parse pre-pass: silhouette hulls of every movable instance, unsplit, to find double detections
    # (a bottle also detected as a "mouse") before neighbours are separated from each other.
    duplicate_of: dict[int, int] = {}
    pre: dict[int, dict] = {}
    if pages is not None and detections is not None:
        from realsim.scene.parse import object_hull
        from realsim.scene.segment import CLASS_PRIORS as _CP

        for k, cl in enumerate(seg.objects):
            lab = labels[k] if k < len(labels) else None
            if lab and _CP.get(lab, ("static",))[0] == "dynamic":
                _, inf = object_hull(recon, detections, 2, centres[k], h, half_xy=0.09)
                if "center" in inf:
                    pre[k] = inf
        order = sorted(pre, key=lambda k: -pre[k]["voxels"])
        for a_i, a in enumerate(order):
            if a in duplicate_of:
                continue
            for b in order[a_i + 1:]:
                if b not in duplicate_of and np.linalg.norm(np.subtract(pre[a]["center"], pre[b]["center"])) < 0.035:
                    duplicate_of[b] = a
        centres = [np.asarray(pre[k]["center"]) if k in pre else q for k, q in enumerate(centres)]
        # Static neighbours (a laptop whose mask bled over the can beside it) give up the space the
        # parsed movable objects occupy, so their colliders do not start inside each other.
        from realsim.recon.align import min_area_rect

        movers = [(np.asarray(pre[k]["center"]), min(pre[k]["radius"] + 0.012, 0.07))
                  for k in pre if k not in duplicate_of]
        for k, cl in enumerate(seg.objects):
            if k in pre or not movers:
                continue
            keep = np.ones(len(cl.points), bool)
            for q, rad in movers:
                keep &= np.hypot(cl.points[:, 0] - q[0], cl.points[:, 1] - q[1]) > rad
            if 20 <= keep.sum() < len(keep):
                cl.points, cl.colors = cl.points[keep], cl.colors[keep]
                cl.rect = min_area_rect(cl.points[:, :2])
                cl.z_max = float(cl.points[:, 2].max())
    # Object refinement (scene/refine.py): label the dense MVS points by multi-view mask voting and
    # rebuild each static object as one closed surface from its own points.
    refined_pts = None
    dense_lab = None
    hires = None
    if pages is not None and detections is not None and environment in ("studio", "room"):
        from realsim.scene.refine import hires_recon, label_points, load_dense_cloud

        dense = load_dense_cloud(run)
        if dense is not None:
            Pd = dense["points"]
            m_ = (Pd[:, 2] > h - 0.01) & (Pd[:, 2] < h + 0.6) & _in_rect(Pd[:, :2], rect, 0.05)
            dense_P, dense_N = Pd[m_], dense["normals"][m_]
            dense_lab = label_points(dense_P, recon, detections, 2, [cl.points for cl in seg.objects])
            refined_pts = []
    for k, cl in enumerate(seg.objects):
        oid = f"obj_{k:02d}"
        model = om.model_object(cl, h)
        if getattr(cl, "shape", None) and cl.shape["type"] == "cylinder":
            # Class-conditioned fit: the collision is the fitted upright cylinder, the body sits on the desk.
            r_, H_ = cl.shape["radius"], cl.shape["height"]
            model.pos = np.array([cl.shape["center"][0], cl.shape["center"][1], h + H_ / 2])
            model.yaw = 0.0
            model.height = H_
            model.primitive = Geom(type="cylinder", size=[r_, H_ / 2], pos=[0.0, 0.0, 0.0])
            model.mesh_local = trimesh.creation.cylinder(radius=r_, height=H_, sections=24)
            model.volume = float(np.pi * r_ * r_ * H_)
        size = model.mesh_local.extents
        label = labels[k] if k < len(labels) else None
        if environment in ("studio", "room") and pages is not None and label in ("book",) and model.height < 0.05:
            # A sheet of paper or a flat notebook is part of the desk's clean texture, not an object.
            log.setdefault("flattened", []).append(oid)
            pairs.append((cl, h + 0.025))
            continue
        from realsim.scene.segment import CLASS_PRIORS
        prior = CLASS_PRIORS.get(label)
        if prior:
            dynamic = prior[0] == "dynamic"
        elif any(labels):          # semantic scene: unlabelled geometry is clutter, kept static
            dynamic = False
        else:                      # geometry only: small things are movable
            dynamic = max(size[:2]) < 0.45 and size[2] < 0.45
        sels = None
        if pages is not None:
            sels = [np.flatnonzero(_object_faces(page, cl, h, model.pos[2] + model.height / 2)) for page in pages]
            if getattr(cl, "shape", None) and cl.shape["type"] == "cylinder":
                # Put the fitted cylinder where the object's own visual faces are, so the gripper closes
                # on what the camera sees, not on an invisible collider beside it.
                vx = np.concatenate([page["v"][page["f"][sel]].reshape(-1, 3)
                                     for page, sel in zip(pages, sels) if len(sel)] or [np.zeros((0, 3))])
                band = vx[(vx[:, 2] > h + 0.01) & (vx[:, 2] < h + min(0.06, model.height * 0.6))]
                if len(band) > 30:
                    model.pos[:2] = np.median(band[:, :2], axis=0)
        hull = None
        if pages is not None and dynamic and detections is not None:
            # Object parse: rebuild the movable object from its silhouettes (scene/parse.py) - stereo
            # loses the shiny or clear upper half of cans and bottles, the masks do not.
            from realsim.scene.parse import object_hull
            from realsim.scene.segment import MIN_HEIGHT, RADIUS, ROUND

            if k in duplicate_of:
                log.setdefault("parse", {})[oid] = {"duplicate_of": f"obj_{duplicate_of[k]:02d}"}
                pairs.append((cl, h + 0.3))
                continue
            near = [q for j, q in enumerate(centres)
                    if j != k and j not in duplicate_of and 0.005 < np.linalg.norm(q - model.pos[:2]) < 0.2]
            hull, hinfo = object_hull(recon, detections, 2, model.pos[:2], h,
                                      half_xy=max(0.07, float(np.max(model.mesh_local.extents[:2])) * 0.8),
                                      neighbours=near)
            log.setdefault("parse", {})[oid] = hinfo
            if hull is not None and any(np.linalg.norm(np.asarray(hinfo["center"]) - q) < 0.035
                                        for q in hull_centres):
                # A second detection of an object already parsed (e.g. a bottle also called "mouse").
                log["parse"][oid]["duplicate"] = True
                pairs.append((cl, h + hinfo["height"]))
                continue
            if hull is not None:
                hull_centres.append(np.asarray(hinfo["center"]))
            if hull is not None and getattr(cl, "shape", None) and cl.shape["type"] == "cylinder":
                rmin, rmax = RADIUS.get(label, (0.02, 0.07))
                H_ = float(np.clip(hinfo["height"], MIN_HEIGHT.get(label, 0.05), ROUND.get(label, 0.4)))
                r_ = float(np.clip(hinfo["radius"] * 0.9, rmin, rmax))
                model.pos = np.array([hinfo["center"][0], hinfo["center"][1], h + H_ / 2])
                model.height = H_
                model.primitive = Geom(type="cylinder", size=[r_, H_ / 2], pos=[0.0, 0.0, 0.0])
                model.mesh_local = trimesh.creation.cylinder(radius=r_, height=H_, sections=24)
                model.volume = float(np.pi * r_ * r_ * H_)
        # A concave static object (an open laptop) next to a parsed movable one gets a convex
        # decomposition, so its collider hugs the lid and base instead of filling the gap the can is in.
        crowding = any(np.linalg.norm(np.asarray(pre[j]["center"]) - model.pos[:2])
                       < float(np.max(model.mesh_local.extents[:2])) / 2 + pre[j]["radius"]
                       for j in pre if j != k and j not in duplicate_of) if pages is not None and detections is not None else False
        geoms, how = om.collision_geoms(model, assets, oid, use_coacd and (dynamic or crowding))
        body = homogeneous(quat_to_mat(yaw_quat(model.yaw)), model.pos)
        surf = None
        n_own = np.count_nonzero(dense_lab == k) if dense_lab is not None else 0
        if dense_lab is not None and n_own >= (3000 if dynamic else 400):
            from realsim.scene.refine import object_surface

            surf, rinfo = object_surface(dense_P[dense_lab == k], dense_N[dense_lab == k], h)
            log.setdefault("refine", {})[oid] = rinfo
        if surf is not None:
            if hires is None:
                from realsim.scene.refine import hires_recon

                hires = hires_recon(run, recon, every=3)
            stats = bake(surf, hires, assets / f"{oid}.obj", atlas=2048, max_faces=25_000,
                         world_to_local=np.linalg.inv(body))
            vis_meshes, vis_textures = [f"assets/{oid}.obj"], [f"assets/{stats['texture']}"]
            stats["refined"] = "dense points + mask voting + Poisson"
            refined_pts.append(dense_P[dense_lab == k])
        elif hull is not None:
            stats = bake(hull, recon, assets / f"{oid}.obj", atlas=1024, max_faces=12_000,
                         world_to_local=np.linalg.inv(body))
            vis_meshes, vis_textures = [f"assets/{oid}.obj"], [f"assets/{stats['texture']}"]
            stats["parse"] = "visual hull"
        elif pages is not None:
            # Visual = the object's own faces of the photogrammetry mesh, with their texture.
            vis_meshes, vis_textures = [], []
            from realsim.scene.cleanup import clean_faces

            for pk, page in enumerate(pages):
                sel = clean_faces(page["v"], page["f"], sels[pk])
                if len(sel) == 0 or page["texture"] is None:
                    continue
                _write_piece(assets / f"{oid}_p{pk}.obj", page, sel, np.linalg.inv(body))
                vis_meshes.append(f"assets/{oid}_p{pk}.obj")
                vis_textures.append(f"assets/{page['texture']}")
            stats = {"seen_fraction": 0.95, "pieces": len(vis_meshes)}
        else:
            world_mesh = model.mesh_local.copy()
            world_mesh.apply_transform(body)
            # Colour the solid from the nearest observed points (fallback for faces no frame sees).
            from scipy.spatial import cKDTree
            _, nn = cKDTree(cl.points).query(world_mesh.vertices)
            world_mesh.visual = trimesh.visual.ColorVisuals(world_mesh, vertex_colors=cl.colors[nn])
            stats = bake(world_mesh, recon, assets / f"{oid}.obj", atlas=1024, max_faces=12_000,
                         world_to_local=np.linalg.inv(body))
            vis_meshes, vis_textures = [f"assets/{oid}.obj"], [f"assets/{stats['texture']}"]
        np.save(assets / f"{oid}_points.npy",
                ((cl.points - model.pos) @ quat_to_mat(yaw_quat(model.yaw))).astype(np.float32))
        objects.append(ObjectSpec(
            id=oid, label=label or "clutter", role="dynamic" if dynamic else "static", pos=model.pos.tolist(),
            quat=yaw_quat(model.yaw).tolist(),
            visual=Visual(meshes=vis_meshes, textures=vis_textures),
            collision=geoms, mass=(prior[2] if prior else om.default_mass(model.volume)) if dynamic else None,
            graspable=(bool(prior[1] and min(size[:2]) < 0.11) if prior else bool(min(size[:2]) < 0.075))
            if dynamic else False,
            observed_points=f"assets/{oid}_points.npy", supported_by="table",
            confidence=float(np.clip(stats["seen_fraction"], 0, 1)),
            notes=f"{how}; extents {np.round(size, 3).tolist()} m; texture seen {stats['seen_fraction']:.0%}"))
        log["objects"].append({"id": oid, "collision": how, **stats})
        pairs.append((cl, objects[-1].pos[2] + objects[-1].half_extents()[2]))

    # Room obstacles (chairs, cabinets) belong to the captured room; the studio environment has none.
    for k, cl in enumerate(seg.obstacles if (pages is None or environment not in ("studio", "room")) else []):
        z0, z1 = 0.0, cl.z_max
        objects.append(ObjectSpec(id=f"static_{k:02d}", label="obstacle", role="static",
                                  collision=[_rect_box(cl.rect, z0, z1)],
                                  notes="room geometry from the coarse reconstruction (box proxy)"))

    # Background visuals: room mesh outside the work volume, fine mesh of the work surface with the
    # objects cut out, and a patch under each object so moving it does not reveal a hole.
    margin = 0.1
    fine_lo = np.array([-rect["size"][0] / 2 - margin, -rect["size"][1] / 2 - margin, h - 0.05])
    fine_hi = np.array([rect["size"][0] / 2 + margin, rect["size"][1] / 2 + margin, h + 0.55])
    c = room.triangles_center
    in_fine = np.all((c >= fine_lo) & (c <= fine_hi), axis=1)
    room_cut = room.submesh([np.flatnonzero(~in_fine)], append=True)
    wc = work.triangles_center
    keep = np.ones(len(work.faces), bool)
    for cl in seg.objects:
        keep &= ~(_in_rect(wc[:, :2], cl.rect, 0.012) & (wc[:, 2] > h + 0.003))
    keep &= np.all((wc >= fine_lo) & (wc <= fine_hi), axis=1)
    work_cut = work.submesh([np.flatnonzero(keep)], append=True)
    top_cols = np.asarray(work.visual.vertex_colors)[:, :3]
    on_top = np.abs(work.vertices[:, 2] - h) < 0.004
    table_color = np.median(top_cols[on_top], axis=0) if on_top.any() else np.array([128, 128, 128])
    # Planar regularisation: the desk top and the floor are planes, and per-frame depth noise makes them
    # wavy. Snap mesh vertices that lie within a few centimetres of either plane onto it.
    work_cut = _snap_to_plane(work_cut, h, 0.015, rect)
    room_cut = _snap_to_plane(room_cut, 0.0, 0.03, None)
    # One patch under the whole desk top (not just under objects): fills reconstruction holes too.
    # With photogrammetry the desk mesh itself is the surface; the patch sits 1.2 cm under it so it only
    # shows through holes (at 2 mm it poked through MVS noise and turned the desk into baked glare).
    patches = [_patch_grid(rect, h - (0.012 if pages is not None else 0.002), table_color, cell=0.02)]
    work_bg = trimesh.util.concatenate([work_cut] + patches)
    bg_meshes, bg_textures = [], []
    bake_sets = (("room", room_cut, 80_000), ("work_surface", work_bg, 60_000))
    if pages is not None and environment in ("studio", "room"):
        # Clean-up (scene/cleanup.py): a flat desk with a median-of-views texture and a plain frame, the
        # things on the desk that are not objects (cables, chargers) as cleaned mesh pieces, and a
        # standard simulation environment instead of the room.
        from realsim.scene.cleanup import clean_desk, clean_faces

        x0, x1 = -rect["size"][0] / 2 + rect["center"][0], rect["size"][0] / 2 + rect["center"][0]
        y0, y1 = -rect["size"][1] / 2 + rect["center"][1], rect["size"][1] / 2 + rect["center"][1]
        thick = 0.03
        slab = ((x0, y0, h - thick), (x1, y1, h - 0.0005))
        if seg.legs:
            legs = []
            for leg in seg.legs:
                b = _rect_box(leg, 0.0, h - thick)
                legs.append((np.subtract(b.pos, b.size), np.add(b.pos, b.size)))
        else:
            inset, w_ = 0.06, 0.05
            legs = [((x - w_ / 2, y - w_ / 2, 0.0), (x + w_ / 2, y + w_ / 2, h - thick))
                    for x in (x0 + inset, x1 - inset) for y in (y0 + inset, y1 - inset)]
        support.collision = [_rect_box(rect, h - thick, h)] + [
            Geom(type="box", size=((np.subtract(hi, lo)) / 2).tolist(), pos=((np.add(hi, lo)) / 2).tolist())
            for lo, hi in legs]
        fps = [{"center": list(o.pos[:2]), "size": (2 * o.half_extents()[:2]).tolist(),
                "yaw": float(2 * np.arctan2(o.quat[3], o.quat[0]))} for o in objects
               if o.role != "support" and 2 * o.half_extents()[2] > 0.025]
        d_meshes, d_textures, d_info = clean_desk(recon, rect, h, assets, [slab] + legs, footprints=fps)
        support.visual = Visual(meshes=d_meshes, textures=d_textures)
        log["desk"] = d_info
        from PIL import Image as _Image

        from realsim.scene.cleanup import drop_desk_skin

        n_items = 0
        for pk, page in enumerate(pages):
            c = page["centers"]
            keep = _in_rect(c[:, :2], rect, -0.01) & (c[:, 2] > h + 0.0015) & (c[:, 2] < h + 0.6)
            if refined_pts:
                # The refined objects already draw these faces (a keyboard that used to be loose).
                from scipy.spatial import cKDTree

                dd, _ = cKDTree(np.concatenate(refined_pts)).query(c, distance_upper_bound=0.008)
                keep &= ~np.isfinite(dd)
            for cl, top in pairs:
                keep &= ~_object_faces(page, cl, h, top)
            sel = np.flatnonzero(keep)
            if page["texture"] is not None:
                # Desk-coloured faces at desk level are the old desk mesh: the clean plane replaces them.
                band = np.flatnonzero(_in_rect(c[:, :2], rect, 0.03) & (np.abs(c[:, 2] - h) < 0.012))
                img = np.asarray(_Image.open(assets / page["texture"]).convert("RGB"))
                kept_band = set(drop_desk_skin(page, img, band, h).tolist())
                low = c[sel, 2] < h + 0.012
                sel = sel[~low | np.isin(sel, list(kept_band))]
            sel = clean_faces(page["v"], page["f"], sel)
            if page["texture"] is None or len(sel) == 0:
                continue
            _write_piece(assets / f"desk_items_p{pk}.obj", page, sel)
            bg_meshes.append(f"assets/desk_items_p{pk}.obj")
            bg_textures.append(f"assets/{page['texture']}")
            n_items += len(sel)
        log["desk_items_faces"] = n_items
        if environment == "room":
            # The real room around the cleaned desk: a room box textured with the per-texel median of
            # the full-resolution frames, with people masked out (they walk through the capture).
            from realsim.recon.instances import detect_people
            from realsim.scene.backdrop import build_backdrop
            from realsim.scene.refine import hires_recon

            if hires is None:
                hires = hires_recon(run, recon, every=3)
            people = detect_people(hires)
            H_ = recon.images.shape[1]
            fallback = {"ceiling": recon.images[:, : H_ // 8].reshape(-1, 3).mean(0).astype(int).tolist()}
            bd_meshes, bd_textures, bd_info = build_backdrop(hires, np.asarray(room.vertices), rect, assets,
                                                             fallback=fallback, exclude=people, texel=0.004)
            bd_info["people_masked_frames"] = int(sum(m.any() for m in people.values()))
            log["backdrop"] = bd_info
            bg_meshes += bd_meshes
            bg_textures += bd_textures
        bake_sets = ()
    elif pages is not None:
        # Photogrammetry: the textured MVS mesh is the background as-is (minus the objects, which carry
        # their own pieces); only the patch under the desk is baked.
        from realsim.scene.backdrop import build_backdrop

        H_ = recon.images.shape[1]
        fallback = {"ceiling": recon.images[:, : H_ // 8].reshape(-1, 3).mean(0).astype(int).tolist()}
        bd_meshes, bd_textures, bd_info = build_backdrop(recon, np.asarray(room.vertices), rect, assets,
                                                         fallback=fallback)
        log["backdrop"] = bd_info
        # Keep the MVS mesh for what it is good at (the desk, things on and around it); the proxy room
        # replaces the noisy floor and wall fragments.
        cR = np.array([[np.cos(bd_info["yaw"]), -np.sin(bd_info["yaw"])], [np.sin(bd_info["yaw"]), np.cos(bd_info["yaw"])]])
        b = bd_info["bounds"]
        for pk, page in enumerate(pages):
            c = page["centers"]
            loc = (c[:, :2] - np.asarray(bd_info["centre"])) @ cR
            inside = ((loc[:, 0] > b["xmin"] + 0.25) & (loc[:, 0] < b["xmax"] - 0.25)
                      & (loc[:, 1] > b["ymin"] + 0.25) & (loc[:, 1] < b["ymax"] - 0.25))
            near_desk = _in_rect(c[:, :2], rect, 0.35)
            keep = inside & (near_desk | ((c[:, 2] > 0.12) & (np.linalg.norm(loc, axis=1) < 3.0)))
            for cl, top in pairs:
                keep &= ~_object_faces(page, cl, h, top)
            if page["texture"] is None or not keep.any():
                continue
            _write_piece(assets / f"room_p{pk}.obj", page, np.flatnonzero(keep))
            bg_meshes.append(f"assets/room_p{pk}.obj")
            bg_textures.append(f"assets/{page['texture']}")
        bg_meshes += bd_meshes
        bg_textures += bd_textures
        bake_sets = (("desk_patch", trimesh.util.concatenate(patches), 20_000),)
    for stem, mesh, faces in bake_sets:
        if len(mesh.faces) == 0:
            continue
        stats = bake(mesh, recon, assets / f"{stem}.obj", atlas=atlas, max_faces=faces)
        bg_meshes.append(f"assets/{stem}.obj")
        bg_textures.append(f"assets/{stats['texture']}")
        log[stem] = stats
    background = ObjectSpec(id="room", label="room", role="static",
                            visual=Visual(meshes=bg_meshes, textures=bg_textures),
                            collision=[Geom(type="plane", size=[5.0, 5.0])],
                            notes="photo-textured static room; floor plane at z=0")

    lights = [Light(pos=[0.6, -0.8, h + 1.8], dir=list(-np.array([0.6, -0.8, 1.8]) / np.linalg.norm([0.6, -0.8, 1.8])),
                    diffuse=[0.22, 0.22, 0.22], castshadow=True),
              Light(pos=[-1.0, 1.0, h + 1.6], dir=[0.45, -0.45, -0.77], diffuse=[0.06, 0.06, 0.06], castshadow=False)]
    # Backdrop for whatever the reconstruction does not cover: the video's upper / lower average colour.
    H = recon.images.shape[1]
    sky_top = (recon.images[:, : H // 3].reshape(-1, 3).mean(0) / 255).round(3).tolist()
    sky_bottom = (recon.images[:, 2 * H // 3:].reshape(-1, 3).mean(0) / 255).round(3).tolist()
    if pages is not None and environment in ("studio", "room"):
        background.notes = ("standard simulation environment (sky, checker ground plane at z=0) + desk items"
                            if environment == "studio" else "photographic room box (people masked) + desk items")
    spec = SceneSpec(name=name or run.root.name, background=background, objects=objects, lights=lights,
                     environment=environment if pages is not None else "photo",
                     sky_top=sky_top, sky_bottom=sky_bottom)
    spec.save(run.scene_json, note="built from reconstruction")
    write_json(run.scene / "build_log.json", log)
    write_outputs(spec, run)
    return spec


def write_outputs(spec: SceneSpec, run: Run) -> None:
    write_mjcf(spec, run.scene)
    write_urdf(spec, run.scene)

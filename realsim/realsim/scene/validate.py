"""Is the scene physically sound, and does it look like the video?

Physics (no robot): it compiles from MJCF and from URDF; nothing starts interpenetrating; when the
simulation runs, dynamic objects stay put (an object that drops, slides or tips was placed wrong or
has bad collision geometry); masses are plausible for their size.

Fidelity: collision geometry covers the object's observed surface points; rendering the scene from
the keyframe poses reproduces the video (PSNR / SSIM), the reconstructed depth, and each object's
silhouette (IoU of the rendered object vs where its observed points project).

Each problem becomes an `issue` with the object id and a suggested fix, which is what autofix and
the agent act on.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from realsim.geometry import quat_to_mat
from realsim.project import Run, write_json
from realsim.recon.base import Reconstruction
from realsim.scene.spec import SceneSpec


def _body_pose(data, bid):
    return data.xpos[bid].copy(), data.xmat[bid].reshape(3, 3).copy()


def physics_check(xml_path: Path, spec: SceneSpec, settle_s: float = 2.0) -> dict:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    issues, per_object = [], {}

    ids = {o.id: model.body(o.id).id for o in spec.objects}
    names = {v: k for k, v in ids.items()}
    names[model.body(spec.background.id).id] = spec.background.id
    for c in data.contact[: data.ncon]:
        b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
        if c.dist < -0.004 and b1 != b2:
            a, b = names.get(b1, str(b1)), names.get(b2, str(b2))
            issues.append({"object": a, "other": b, "kind": "penetration", "depth_m": round(-float(c.dist), 4),
                           "fix": f"separate {a} and {b} or shrink their collision geometry"})

    start = {oid: _body_pose(data, bid) for oid, bid in ids.items()}
    steps = int(settle_s / model.opt.timestep)
    for _ in range(steps):
        mujoco.mj_step(model, data)
    for o in spec.dynamic():
        bid = ids[o.id]
        p0, R0 = start[o.id]
        p1, R1 = _body_pose(data, bid)
        dz = float(p1[2] - p0[2])
        dxy = float(np.linalg.norm(p1[:2] - p0[:2]))
        ang = float(np.rad2deg(np.arccos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1))))
        speed = float(np.linalg.norm(data.cvel[bid]))
        per_object[o.id] = {"drop_m": round(-dz, 4), "slide_m": round(dxy, 4), "rotation_deg": round(ang, 2),
                            "final_speed": round(speed, 4), "settled_pos": p1.tolist(),
                            "settled_quat": _mat_quat(R1).tolist()}
        if p1[2] < 0.05 and p0[2] > 0.1:
            issues.append({"object": o.id, "kind": "fell", "fix": "object fell off its support: check its footprint "
                           "against the table edge and its collision geometry"})
        elif -dz > 0.004:
            issues.append({"object": o.id, "kind": "floating", "drop_m": round(-dz, 4),
                           "fix": "lower the object onto its support (autofix: settle-and-snap)"})
        elif dz > 0.004:
            issues.append({"object": o.id, "kind": "pushed_up", "rise_m": round(dz, 4),
                           "fix": "object starts inside its support: raise it or trim its collision bottom"})
        if dxy > 0.01 or ang > 5:
            issues.append({"object": o.id, "kind": "unstable", "slide_m": round(dxy, 4), "rotation_deg": round(ang, 1),
                           "fix": "the resting pose is not stable: flatten the collision bottom, use a primitive, "
                                  "or check that it is not perched on another object"})
        vol = float(np.prod(np.maximum(o.half_extents() * 2, 1e-3)))
        density = (o.mass or 0) / vol
        if not 30 <= density <= 3000:
            issues.append({"object": o.id, "kind": "mass", "density": round(density, 1),
                           "fix": f"mass {o.mass} kg over a {vol * 1e6:.0f} cm^3 bounding box is implausible"})
    return {"issues": issues, "objects": per_object}


def urdf_check(urdf_path: Path, spec: SceneSpec) -> dict:
    import mujoco

    try:
        model = mujoco.MjModel.from_xml_path(str(urdf_path))
    except Exception as exc:
        return {"ok": False, "error": str(exc)[:500]}
    want = {o.id for o in spec.objects}
    have = {model.body(i).name for i in range(model.nbody)}
    missing = sorted(want - have)
    free = int(np.sum(model.jnt_type == 0))
    return {"ok": not missing and free == len(spec.dynamic()), "bodies": int(model.nbody), "free_joints": free,
            "missing": missing}


def coverage_check(spec: SceneSpec, scene_dir: Path) -> dict:
    """Fraction of each object's observed points inside (or within 1 cm of) its collision geometry."""
    import trimesh

    out, issues = {}, []
    for o in spec.objects:
        if not o.observed_points or not (scene_dir / o.observed_points).exists():
            continue
        pts = np.load(scene_dir / o.observed_points)
        if len(pts) > 3000:
            pts = pts[np.random.default_rng(0).choice(len(pts), 3000, replace=False)]
        dist = np.full(len(pts), np.inf)
        for g in o.collision:
            R, t = quat_to_mat(g.quat), np.array(g.pos)
            local = (pts - t) @ R
            if g.type == "box":
                q = np.abs(local) - np.array(g.size)
                d = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
            elif g.type == "cylinder":
                dr = np.hypot(local[:, 0], local[:, 1]) - g.size[0]
                dz = np.abs(local[:, 2]) - g.size[1]
                q = np.stack([dr, dz], 1)
                d = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)
            elif g.type == "sphere":
                d = np.linalg.norm(local, axis=1) - g.size[0]
            elif g.type == "mesh":
                # Collision meshes are convex (MuJoCo uses the hull): distance to the farthest
                # supporting half-space is exact inside and a tight lower bound outside.
                from scipy.spatial import ConvexHull
                hull = ConvexHull(trimesh.load(scene_dir / g.mesh, force="mesh").vertices)
                eq = hull.equations
                d = (local @ eq[:, :3].T + eq[:, 3]).max(1)
            else:
                continue
            dist = np.minimum(dist, d)
        inside = float(np.mean(dist < 0.01))
        out[o.id] = {"points_covered": round(inside, 3), "p95_outside_m": round(float(np.percentile(np.maximum(dist, 0), 95)), 4)}
        if inside < 0.9:
            issues.append({"object": o.id, "kind": "coverage", "points_covered": round(inside, 3),
                           "fix": "collision geometry misses observed surface: enlarge/re-fit it or use a hull"})
    return {"issues": issues, "objects": out}


def visual_check(xml_path: Path, spec: SceneSpec, recon: Reconstruction, scene_dir: Path, views: list[int] | None = None,
                 width: int = 320, save_dir: Path | None = None) -> dict:
    """Render the scene from keyframe poses and compare with the video frames."""
    import cv2
    from skimage.metrics import structural_similarity

    from realsim.geometry import scale_intrinsics
    from realsim.render.mj import ProbeRenderer, load_model

    model, data = load_model(xml_path)
    H0, W0 = recon.hw
    height = round(width * H0 / W0)
    r = ProbeRenderer(model, data, width, height)
    views = views if views is not None else list(np.linspace(0, recon.n - 1, min(8, recon.n)).round().astype(int))
    bodies = {o.id: model.body(o.id).id for o in spec.objects}
    obj_pts = {}
    for o in spec.objects:
        if o.observed_points and (scene_dir / o.observed_points).exists():
            local = np.load(scene_dir / o.observed_points)
            obj_pts[o.id] = local @ quat_to_mat(o.quat).T + np.array(o.pos)
    per_view, per_obj = [], {oid: [] for oid in obj_pts}
    for v in views:
        K = scale_intrinsics(recon.K[v], width / W0, height / H0)
        r.set_pose(recon.cam_to_world[v], K)
        sim = r.rgb()
        sim_depth = r.depth()
        seg = r.body_ids()
        ref = cv2.resize(recon.images[v], (width, height), interpolation=cv2.INTER_AREA)
        ref_depth = cv2.resize(recon.depth[v], (width, height), interpolation=cv2.INTER_NEAREST)
        mse = np.mean((sim.astype(float) - ref.astype(float)) ** 2)
        psnr = float(10 * np.log10(255 ** 2 / max(mse, 1e-6)))
        ssim = float(structural_similarity(sim, ref, channel_axis=2, data_range=255))
        valid = (ref_depth > 0) & (sim_depth > 0) & (sim_depth < 20)
        depth_rel = float(np.median(np.abs(sim_depth[valid] - ref_depth[valid]) / ref_depth[valid])) if valid.any() else None
        per_view.append({"view": int(v), "psnr": round(psnr, 2), "ssim": round(ssim, 3),
                         "depth_abs_rel": round(depth_rel, 4) if depth_rel is not None else None})
        w2c = np.linalg.inv(recon.cam_to_world[v])
        for oid, pts in obj_pts.items():
            pc = pts @ w2c[:3, :3].T + w2c[:3, 3]
            front = pc[:, 2] > 0.05
            uv = pc[front, :2] / pc[front, 2:3] * np.diag(K)[:2] + K[:2, 2]
            z = pc[front, 2]
            ok = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
            uv, z = uv[ok].astype(int), z[ok]
            vis = (ref_depth[uv[:, 1], uv[:, 0]] <= 0) | (np.abs(ref_depth[uv[:, 1], uv[:, 0]] - z) < 0.03)
            obs = np.zeros((height, width), np.uint8)
            obs[uv[vis, 1], uv[vis, 0]] = 1
            obs = cv2.morphologyEx(obs, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            if obs.sum() < 30:
                continue
            rendered = seg == bodies[oid]
            iou = float((rendered & (obs > 0)).sum() / max((rendered | (obs > 0)).sum(), 1))
            per_obj[oid].append(iou)
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            diff = cv2.applyColorMap(np.clip(np.abs(sim.astype(int) - ref.astype(int)).mean(2) * 3, 0, 255)
                                     .astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
            cv2.imwrite(str(save_dir / f"view_{v:04d}.jpg"),
                        cv2.cvtColor(np.hstack([ref, sim, diff]), cv2.COLOR_RGB2BGR))
    r.close()
    issues, objs = [], {}
    for oid, ious in per_obj.items():
        if not ious:
            continue
        m = float(np.mean(ious))
        objs[oid] = {"silhouette_iou": round(m, 3)}
        if m < 0.6:
            issues.append({"object": oid, "kind": "silhouette", "iou": round(m, 3),
                           "fix": "rendered object does not line up with the video: check pose, size and yaw"})
    summary = {k: round(float(np.mean([p[k] for p in per_view if p[k] is not None])), 4)
               for k in ("psnr", "ssim", "depth_abs_rel")}
    return {"summary": summary, "views": per_view, "objects": objs, "issues": issues}


def validate(run: Run, render: bool = True) -> dict:
    spec = SceneSpec.load(run.scene_json)
    xml = run.scene / "scene.xml"
    report = {"version": spec.version, "compile": "ok"}
    try:
        report["physics"] = physics_check(xml, spec)
    except Exception as exc:
        report["compile"] = f"failed: {exc}"
        report["issues"] = [{"object": None, "kind": "compile", "fix": str(exc)[:400]}]
        write_json(run.scene / "report.json", report)
        return report
    report["urdf"] = urdf_check(run.scene / "urdf" / "scene.urdf", spec)
    report["coverage"] = coverage_check(spec, run.scene)
    issues = list(report["physics"]["issues"]) + list(report["coverage"]["issues"])
    if not report["urdf"]["ok"]:
        issues.append({"object": None, "kind": "urdf", "fix": f"URDF does not match the scene: {report['urdf']}"})
    if render:
        recon = Reconstruction.load(run.recon_npz)
        report["visual"] = visual_check(xml, spec, recon, run.scene, save_dir=run.scene / "renders")
        issues += report["visual"]["issues"]
    report["issues"] = issues
    report["ok"] = not issues
    write_json(run.scene / "report.json", report)
    return report


def _mat_quat(R):
    from realsim.geometry import mat_to_quat
    return mat_to_quat(R)

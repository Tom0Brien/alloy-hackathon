"""Fast unit tests: geometry conventions, texture helpers, spec/URDF round trips, splat PLY IO."""

import numpy as np
import pytest

import realsim  # noqa: F401  (sets MUJOCO_GL)
from realsim.geometry import (backproject, cam_pose_cv_to_mujoco, homogeneous, intrinsics_from_fovy, look_at,
                              mujoco_cam_to_cv, project, quat_to_mat, rotation_between, yaw_quat)


def test_project_backproject_roundtrip():
    K = intrinsics_from_fovy(55, 64, 48)
    P = look_at(np.array([1.0, -1.0, 1.5]), np.array([0.0, 0.0, 0.7]))
    depth = np.full((48, 64), 2.0, np.float32)
    pts, rc = backproject(K, depth, P)
    uv, z = project(K, np.linalg.inv(P), pts)
    assert np.allclose(z, 2.0, atol=1e-6)
    assert np.allclose(uv, rc[:, ::-1] + 0.5, atol=1e-6)


def test_mujoco_camera_convention_matches_opencv():
    import mujoco

    P = look_at(np.array([0.5, -1.2, 1.4]), np.array([0.0, 0.1, 0.75]))
    pos, quat = cam_pose_cv_to_mujoco(P)
    m = mujoco.MjModel.from_xml_string(
        f'<mujoco><worldbody><camera name="c" pos="{" ".join(map(str, pos))}" '
        f'quat="{" ".join(map(str, quat))}"/></worldbody></mujoco>')
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert np.allclose(mujoco_cam_to_cv(d.cam_xpos[0], d.cam_xmat[0]), P, atol=1e-6)


def test_rotation_between():
    a, b = np.array([0.1, 0.2, 0.97]), np.array([0.0, 0.0, 1.0])
    R = rotation_between(a, b)
    assert np.allclose(R @ (a / np.linalg.norm(a)), b, atol=1e-9)
    assert np.allclose(quat_to_mat(yaw_quat(0.3)) @ [1, 0, 0], [np.cos(0.3), np.sin(0.3), 0])


def test_push_pull_fill_has_no_black_gutters():
    from realsim.scene.texture import push_pull_fill

    img = np.zeros((64, 64, 3), np.uint8)
    img[:20, :20] = [200, 100, 50]
    valid = np.zeros((64, 64), bool)
    valid[:20, :20] = True
    out = push_pull_fill(img, valid)
    assert out[~valid].min() > 0
    assert np.array_equal(out[valid], img[valid])


def test_per_corner_obj_loads_in_mujoco(tmp_path):
    import mujoco
    import trimesh

    from realsim.scene.texture import write_obj

    box = trimesh.creation.box((0.1, 0.1, 0.1))
    uvs = np.random.default_rng(0).random((len(box.faces) * 3, 2))
    write_obj(tmp_path / "b.obj", box.vertices, box.faces, uvs, per_corner=True)
    m = mujoco.MjModel.from_xml_string(
        f'<mujoco><asset><mesh name="b" file="{tmp_path / "b.obj"}"/></asset>'
        '<worldbody><geom type="mesh" mesh="b"/></worldbody></mujoco>')
    assert m.mesh_texcoordnum[0] == len(box.faces) * 3


def _tiny_spec():
    from realsim.scene.spec import Geom, ObjectSpec, SceneSpec

    table = ObjectSpec(id="table", role="support", collision=[
        Geom(type="box", size=[0.5, 0.3, 0.02], pos=[0, 0, 0.72]),
        Geom(type="box", size=[0.45, 0.25, 0.35], pos=[0, 0, 0.35])])
    can = ObjectSpec(id="can", label="can", role="dynamic", pos=[0.1, 0.0, 0.8], mass=0.3,
                     collision=[Geom(type="cylinder", size=[0.033, 0.06])], graspable=True)
    can.visual.proxy = True
    bg = ObjectSpec(id="room", role="static", collision=[Geom(type="plane", size=[3, 3])])
    return SceneSpec(name="tiny", background=bg, objects=[table, can])


def test_spec_to_mjcf_and_urdf_compile(tmp_path):
    import mujoco

    from realsim.project import Run
    from realsim.scene.build import write_outputs
    from realsim.scene.validate import physics_check, urdf_check

    run = Run.at(tmp_path)
    spec = _tiny_spec()
    spec.save(run.scene_json)
    write_outputs(spec, run)
    m = mujoco.MjModel.from_xml_path(str(run.scene / "scene.xml"))
    assert m.body("can").jntnum == 1
    assert urdf_check(run.scene / "urdf" / "scene.urdf", spec)["ok"]
    rep = physics_check(run.scene / "scene.xml", spec, settle_s=0.5)
    kinds = {i["kind"] for i in rep["issues"]}
    assert "fell" not in kinds and "unstable" not in kinds


def test_physics_check_flags_floating_object(tmp_path):
    from realsim.project import Run
    from realsim.scene.build import write_outputs
    from realsim.scene.validate import physics_check

    run = Run.at(tmp_path)
    spec = _tiny_spec()
    spec.get("can").pos = [0.1, 0.0, 0.85]       # 5 cm above the table
    write_outputs(spec, run)
    rep = physics_check(run.scene / "scene.xml", spec, settle_s=0.6)
    assert any(i["kind"] == "floating" and i["object"] == "can" for i in rep["issues"])


def test_splat_ply_roundtrip(tmp_path):
    from realsim.render.hybrid import _read_splat_ply
    from realsim.splat.train import write_splat_ply

    rng = np.random.default_rng(0)
    n = 50
    p = {"means": rng.random((n, 3)), "sh0": rng.random((n, 1, 3)), "shN": rng.random((n, 15, 3)),
         "opacities": rng.random(n), "scales": rng.random((n, 3)), "quats": rng.random((n, 4))}
    write_splat_ply(tmp_path / "s.ply", p)
    q = _read_splat_ply(tmp_path / "s.ply")
    for k in p:
        assert np.allclose(q[k], p[k], atol=1e-6), k


def test_temporal_propagation_is_exact_on_keyframes():
    from realsim.enhance.temporal import propagate

    rng = np.random.default_rng(0)
    base = (rng.random((40, 50, 3)) * 255).astype(np.uint8)
    comps = [np.roll(base, i, axis=1) for i in range(5)]
    keys = {0: np.clip(comps[0].astype(int) + 20, 0, 255).astype(np.uint8),
            4: np.clip(comps[4].astype(int) + 20, 0, 255).astype(np.uint8)}
    out = propagate(comps, keys)
    assert np.array_equal(out[0], keys[0]) and np.array_equal(out[4], keys[4])
    mid = out[2].astype(int) - comps[2].astype(int)
    assert 10 < np.median(mid) <= 20                # the +20 correction carries to in-between frames


def test_agent_tool_rejects_unknown_fields(tmp_path):
    from realsim.agent.tools import SceneTools
    from realsim.project import Run

    run = Run.at(tmp_path)
    _tiny_spec().save(run.scene_json)
    tools = SceneTools(run)
    with pytest.raises(ValueError):
        tools.update_object("can", {"teleport": True})
    tools.update_object("can", {"label": "soda can", "yaw": 30, "mass": 0.37})
    assert tools.spec().get("can").label == "soda can"


def test_homogeneous():
    T = homogeneous(np.eye(3), np.array([1, 2, 3]))
    assert T[2, 3] == 3

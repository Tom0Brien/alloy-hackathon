"""End-to-end on a synthetic capture (CPU, a few minutes): every stage, checked against ground truth.

The oracle reconstruction backend stands in for MapAnything: true camera poses and rendered depth,
degraded with feed-forward-like depth error, pose jitter and an arbitrary output frame.
"""

import json

import numpy as np
import pytest

import realsim  # noqa: F401
from realsim.project import Run, read_json


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from realsim.ingest.frames import select_keyframes
    from realsim.recon.fuse import reconstruct
    from realsim.scene.autofix import autofix
    from realsim.scene.build import build_scene
    from realsim.synthetic.capture import make_capture

    root = tmp_path_factory.mktemp("synthetic")
    video = make_capture(root / "capture", n_frames=90, width=480, height=360)
    run = Run.at(root / "run")
    select_keyframes(video, run, max_frames=24)
    reconstruct(run, backend="oracle", capture_dir=root / "capture")
    build_scene(run, use_coacd=False, atlas=1024)
    autofix(run)
    return run


@pytest.fixture(scope="module")
def truth(run):
    return read_json(run.root.parent / "capture" / "ground_truth.json")


def test_alignment_recovers_table(run, truth):
    al = read_json(run.recon / "alignment.json")
    assert abs(al["work_surface_height"] - truth["table"]["height"]) < 0.015
    size = sorted(al["work_surface_rect"]["size"])
    assert np.allclose(size, sorted(truth["table"]["size"]), atol=0.04)


def test_objects_detected_and_sized(run, truth):
    from realsim.scene.spec import SceneSpec

    spec = SceneSpec.load(run.scene_json)
    found = spec.dynamic()
    assert len(found) == len(truth["objects"])
    for t in truth["objects"]:
        # Match by position in the aligned frame (the synthetic table is centred and axis-aligned).
        o = min(found, key=lambda o: np.linalg.norm(np.array(o.pos[:2]) - np.array(t["xy"])))
        assert np.linalg.norm(np.array(o.pos[:2]) - np.array(t["xy"])) < 0.03, t["name"]
        h = (t["half_size"][2] if t["type"] == "box" else t["half_size"][1]) * 2
        assert abs(o.half_extents()[2] * 2 - h) < 0.025, t["name"]


def test_scene_validates(run):
    from realsim.scene.validate import validate

    rep = validate(run)
    assert rep["compile"] == "ok"
    assert rep["urdf"]["ok"]
    bad = [i for i in rep["issues"] if i["kind"] in ("penetration", "fell", "unstable", "floating", "compile")]
    assert not bad, bad
    assert rep["visual"]["summary"]["psnr"] > 16
    assert rep["visual"]["summary"]["depth_abs_rel"] < 0.03
    assert min(v["silhouette_iou"] for v in rep["visual"]["objects"].values()) > 0.6


def test_agent_tools_render(run):
    from realsim.agent.tools import SceneTools

    tools = SceneTools(run)
    png, meta = tools.render_compare([0, 10])
    assert png[:4] == b"\x89PNG" and len(meta["views"]) == 2
    obj = tools.spec().dynamic()[0].id
    assert tools.view_object(obj)[:4] == b"\x89PNG"


def test_robot_task_and_enhancement(run):
    from realsim.enhance.pipeline import enhance_task
    from realsim.robot.tasks import Rollout, auto_tasks
    from realsim.scene.spec import SceneSpec

    spec = SceneSpec.load(run.scene_json)
    rollout = Rollout(run, spec, resolution=(160, 120), fps=5)
    tasks = auto_tasks(spec, rollout.placement)
    assert tasks, "expected at least one graspable object in reach"
    result = rollout.run_task(tasks[0])
    assert result["success"], result["failure_reasons"]
    rec = np.load(run.task(tasks[0].name) / "wrist.npz")
    assert rec["depth"].shape[0] == rec["seg"].shape[0] == len(rec["t"]) > 10
    assert (rec["seg"] == 1).any()                    # the robot sees its own gripper
    stats = enhance_task(run, tasks[0].name, "classical", keyframe_every=4)
    assert all(s["mean_real_pixel_coverage"] > 0.5 for s in stats)
    assert (run.enhanced(tasks[0].name) / "head.mp4").exists()
    json.dumps(stats)

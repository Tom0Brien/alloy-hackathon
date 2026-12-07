"""Structure-from-motion with COLMAP (pycolmap): camera poses and intrinsics for every frame.

Video frames are ordered, so matching is sequential (each frame against its next `overlap`
neighbours, plus loop closures). That is far cheaper than exhaustive matching and lets us use many
more frames at full resolution, which is what dense multi-view stereo wants. The camera model is
OPENCV (radial + tangential distortion, as phone lenses need); `undistort` then writes the
pinhole-undistorted workspace that MVS consumes.
"""

from __future__ import annotations

import shutil
from pathlib import Path


def run_sfm(image_dir: Path, work: Path, image_names: list[str], overlap: int = 15, max_image_size: int = 2000,
            camera_model: str = "OPENCV", loop_detection: bool = False):
    import pycolmap

    if work.exists():
        shutil.rmtree(work)
    (work / "sparse").mkdir(parents=True)
    db = work / "database.db"
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = camera_model
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.max_image_size = max_image_size
    extraction.use_gpu = False
    extraction.sift.max_num_features = 8192
    pycolmap.extract_features(db, image_dir, image_names=image_names, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader, extraction_options=extraction, device=pycolmap.Device.cpu)
    pairing = pycolmap.SequentialPairingOptions()
    pairing.overlap = overlap
    pairing.quadratic_overlap = True
    pairing.loop_detection = loop_detection
    pycolmap.match_sequential(db, pairing_options=pairing, device=pycolmap.Device.cpu)
    options = pycolmap.IncrementalPipelineOptions()
    options.ba_refine_principal_point = False
    maps = pycolmap.incremental_mapping(db, image_dir, work / "sparse", options=options)
    if not maps:
        raise RuntimeError("COLMAP could not register the frames (too little overlap or texture)")
    best = max(maps, key=lambda k: maps[k].num_reg_images())
    rec = maps[best]
    rec.write(work / "sparse")
    return rec


def undistort(rec_dir: Path, image_dir: Path, out: Path, max_image_size: int = 2000) -> Path:
    import pycolmap

    if out.exists():
        shutil.rmtree(out)
    opts = pycolmap.UndistortCameraOptions()
    opts.max_image_size = max_image_size
    pycolmap.undistort_images(out, rec_dir, image_dir, output_type="COLMAP", undistort_options=opts)
    return out

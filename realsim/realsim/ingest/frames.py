"""Video -> sharp, well-spread keyframes.

Phone walkaround videos have motion blur and long stretches of near-identical frames. Reconstruction
models are memory-bound in the number of views, so we pick a fixed budget of frames: split the video
into equal time windows, take the sharpest frame in each (variance of the Laplacian), and drop a
pick that barely differs from the previous one.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np

from realsim.project import Run, write_json


def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def select_keyframes(video: Path, run: Run, max_frames: int = 48, max_side: int = 1024,
                     min_change: float = 2.0) -> list[Path]:
    meta = iio.immeta(video, plugin="pyav") if _has_pyav() else iio.immeta(video)
    fps = float(meta.get("fps", 30.0) or 30.0)

    scores, thumbs = [], []
    for frame in iio.imiter(video):
        small = cv2.resize(frame, (320, int(320 * frame.shape[0] / frame.shape[1])))
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        scores.append(sharpness(gray))
        thumbs.append(cv2.resize(gray, (64, 48)).astype(np.float32))
    n = len(scores)
    if n == 0:
        raise ValueError(f"no frames decoded from {video}")

    windows = np.array_split(np.arange(n), min(max_frames, n))
    picks: list[int] = []
    for window in windows:
        best = int(window[np.argmax(np.asarray(scores)[window])])
        if picks and np.abs(thumbs[best] - thumbs[picks[-1]]).mean() < min_change:
            continue
        picks.append(best)

    out_dir = run.frames
    for old in out_dir.glob("*.jpg"):
        old.unlink()
    wanted = set(picks)
    paths, records = [], []
    for i, frame in enumerate(iio.imiter(video)):
        if i not in wanted:
            continue
        h, w = frame.shape[:2]
        s = min(1.0, max_side / max(h, w))
        if s < 1.0:
            frame = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        path = out_dir / f"{len(paths):04d}.jpg"
        iio.imwrite(path, frame, quality=95)
        paths.append(path)
        records.append({"file": path.name, "video_frame": i, "time_s": i / fps, "sharpness": scores[i]})

    write_json(out_dir / "index.json", {"video": str(video), "fps": fps, "total_frames": n,
                                        "frames": records})
    return paths


def _has_pyav() -> bool:
    try:
        import av  # noqa: F401
        return True
    except ImportError:
        return False

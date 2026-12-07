"""Semantic object instances: 2D instance masks on the keyframes, lifted onto the 3D mesh.

Geometry alone cannot separate clutter on a desk (cables, chargers and papers touch everything). A
2D instance segmenter can, and the reconstruction tells us exactly which mesh surface each pixel
sees (depth rendered from the MVS mesh). So:

1. run YOLOv8-seg on every keyframe -> masks with a class and a confidence;
2. project the mesh vertices above the work surface into each frame, keep the visible ones (z-test
   against the frame's depth) and record which mask they fall in;
3. associate masks across frames: two detections of the same class that cover overlapping vertex
   sets are the same object (union-find on vertex-set overlap);
4. each vertex takes the instance it was seen in most often (with a minimum number of views).

The result is a labelled point set per object (bottle, cup, laptop, cell phone, mouse, ...), which
replaces geometric clustering for the objects it finds; whatever it does not label stays geometry.
Weights: Ultralytics YOLOv8x-seg (COCO classes), downloaded from GitHub releases.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from realsim.recon.base import Reconstruction

WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x-seg.pt"
# COCO classes worth treating as manipulable / scene objects on a work surface.
TABLETOP = {"bottle", "cup", "wine glass", "bowl", "laptop", "cell phone", "mouse", "keyboard", "book", "scissors",
            "remote", "banana", "apple", "orange", "sandwich", "vase", "teddy bear", "clock", "potted plant",
            "spoon", "fork", "knife", "toothbrush", "backpack", "handbag", "umbrella", "sports ball", "tv"}


@dataclass
class Instance:
    label: str
    score: float
    vertex_ids: np.ndarray
    views: int


def _weights() -> Path:
    path = Path(os.environ.get("REALSIM_MODELS", Path(__file__).resolve().parents[2] / "third_party" / "models"))
    path = path / "yolov8x-seg.pt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(WEIGHTS_URL, path)
    return path


def _largest_component(vertices: np.ndarray, ids: np.ndarray, cell: float) -> np.ndarray:
    from scipy import ndimage

    p = vertices[ids]
    ijk = np.floor((p - p.min(0)) / cell).astype(int)
    grid = np.zeros(ijk.max(0) + 1, bool)
    grid[tuple(ijk.T)] = True
    lab, n = ndimage.label(ndimage.binary_dilation(grid), structure=np.ones((3, 3, 3)))
    if n <= 1:
        return ids
    pl = lab[tuple(ijk.T)]
    keep = np.bincount(pl[pl > 0]).argmax()
    return ids[pl == keep]


def detect(recon: Reconstruction, conf: float = 0.3, stride: int = 1) -> list[list[dict]]:
    """Per keyframe: [{label, score, mask (H, W bool)}]."""
    from ultralytics import YOLO

    model = YOLO(str(_weights()))
    H, W = recon.hw
    out = []
    for i in range(0, recon.n, stride):
        res = model.predict(recon.images[i][..., ::-1], conf=conf, retina_masks=True, verbose=False, imgsz=1024)[0]
        dets = []
        if res.masks is not None:
            for k in range(len(res.boxes)):
                label = res.names[int(res.boxes.cls[k])]
                if label not in TABLETOP:
                    continue
                m = res.masks.data[k].cpu().numpy() > 0.5
                if m.shape != (H, W):
                    import cv2
                    m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                dets.append({"label": label, "score": float(res.boxes.conf[k]), "mask": m})
        out.append(dets)
    return out


def lift(recon: Reconstruction, vertices: np.ndarray, detections: list[list[dict]], stride: int = 1,
         min_views: int = 3, assoc_dist: float = 0.08) -> list[Instance]:
    import cv2

    H, W = recon.hw
    nV = len(vertices)
    records = []                                   # (frame, det index, label, score, vertex ids)
    for fi, dets in enumerate(detections):
        i = fi * stride
        if not dets:
            continue
        w2c = np.linalg.inv(recon.cam_to_world[i])
        pc = vertices @ w2c[:3, :3].T + w2c[:3, 3]
        z = pc[:, 2]
        ok = z > 0.05
        u = np.full(nV, -1)
        v = np.full(nV, -1)
        u[ok] = (pc[ok, 0] / z[ok] * recon.K[i][0, 0] + recon.K[i][0, 2]).astype(int)
        v[ok] = (pc[ok, 1] / z[ok] * recon.K[i][1, 1] + recon.K[i][1, 2]).astype(int)
        ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
        idx = np.flatnonzero(ok)
        d = recon.depth[i][v[idx], u[idx]]
        vis = idx[(d > 0) & (np.abs(d - z[idx]) < np.maximum(0.01, 0.015 * z[idx]))]
        for k, det in enumerate(dets):
            m = cv2.erode(det["mask"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0   # stay off mask edges
            ids = vis[m[v[vis], u[vis]]]
            if len(ids) >= 15:
                records.append((fi, k, det["label"], det["score"], ids))

    # Associate detections across frames: same class and nearby 3D centroids (robust medians of the
    # vertices each mask covers). Overlap chaining would merge every bottle on a desk into one.
    cents = np.array([np.median(vertices[r[4]], axis=0) for r in records]) if records else np.zeros((0, 3))
    parent = list(range(len(records)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a in range(len(records)):
        for b in range(a + 1, len(records)):
            if records[a][2] == records[b][2] and records[a][0] != records[b][0] and \
                    np.linalg.norm(cents[a] - cents[b]) < assoc_dist:
                parent[find(a)] = find(b)
    groups: dict[int, list[int]] = {}
    for a in range(len(records)):
        groups.setdefault(find(a), []).append(a)

    votes = np.zeros((len(groups), nV), np.int16)
    keys = list(groups)
    for g, key in enumerate(keys):
        for a in groups[key]:
            votes[g, records[a][4]] += 1
    best = votes.argmax(0)
    count = votes.max(0)
    instances = []
    for g, key in enumerate(keys):
        members = groups[key]
        frames = {records[a][0] for a in members}
        if len(frames) < min_views:
            continue
        ids = np.flatnonzero((best == g) & (count >= max(min_views, 0.25 * len(frames))))
        if len(ids) < 30:
            continue
        # Keep the largest spatially connected part: mask bleed lands on whatever is behind the object.
        ids = _largest_component(vertices, ids, cell=0.012)
        if len(ids) < 30:
            continue
        instances.append(Instance(records[members[0]][2], float(np.mean([records[a][3] for a in members])), ids,
                                  len(frames)))
    instances.sort(key=lambda x: -len(x.vertex_ids))
    return instances

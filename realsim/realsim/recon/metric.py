"""Metric scale from what is in the scene, not from one assumed number.

Monocular capture has no absolute scale. The old rule (floor-to-table distance = 0.74 m) fails
silently whenever the lowest well-supported plane is not the floor: around a desk it is often the
chair seats, and the dark carpet below is barely reconstructed. On IMG_2125 that made the world about
2.5x too large: laptops a metre wide, a phone held 3 m above the floor, and a real-size robot whose
gripper closed "through" a can that was really a 2.5x-scale can.

Here every detected object votes. For each instance mask in each frame, its pixels are back-projected
with the reconstruction's depth (one view: no cross-view bleed), the object's extents are measured
in the plane of the work surface, and compared with the class's real size. The median over all
votes is robust to a mis-classified object or a mask spilling onto the background. Two independent
checks are reported beside it: the camera's height above the surface (a phone held while walking
round a desk is ~0.45-0.95 m above it) and the floor-to-surface distance (only meaningful if the
floor really is the floor).
"""

from __future__ import annotations

import numpy as np

from realsim.recon.base import Reconstruction

# Real long side and short side of the object's footprint on the table (m), and its upright height.
# Medians of common products; the median across many votes tolerates the spread.
SIZE_PRIORS = {
    "laptop": {"long": 0.32},                      # hinge length of a 13-15" laptop
    "cell phone": {"long": 0.150, "short": 0.072},
    "mouse": {"long": 0.110, "short": 0.062},
    "cup": {"short": 0.066},                        # cans and mugs: diameter
    "bottle": {"short": 0.070},
    "keyboard": {"long": 0.44},
    "book": {"long": 0.24},
}


def _extents(P: np.ndarray) -> tuple[float, float]:
    """Robust footprint (long, short) of points on the table plane via PCA, 5-95 percentile spans."""
    xy = P[:, :2] - np.median(P[:, :2], 0)
    _, _, Vt = np.linalg.svd(xy - xy.mean(0), full_matrices=False)
    a = xy @ Vt[0]
    b = xy @ Vt[1]
    return float(np.subtract(*np.percentile(a, [95, 5]))), float(np.subtract(*np.percentile(b, [95, 5])))


def object_votes(recon: Reconstruction, detections: list[list[dict]], stride: int, surface_h: float,
                 min_px: int = 400) -> list[tuple[str, str, float]]:
    """[(label, 'long'|'short', measured/true)] from single-view back-projection of each mask."""
    import cv2

    votes = []
    for fi, dets in enumerate(detections):
        i = fi * stride
        if i >= recon.n:
            break
        K = recon.K[i]
        T = recon.cam_to_world[i]
        D = recon.depth[i]
        for det in dets:
            prior = SIZE_PRIORS.get(det["label"])
            if not prior or det["score"] < 0.5:
                continue
            # Erode so boundary pixels (whose depth may belong to the background) do not vote.
            m = cv2.erode(det["mask"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            vv, uu = np.nonzero(m & (D > 0))
            if len(vv) < min_px:
                continue
            z = D[vv, uu]
            # Depth discontinuity guard: keep the dominant depth layer of the mask.
            med = np.median(z)
            keep = np.abs(z - med) < 0.35 * med
            vv, uu, z = vv[keep], uu[keep], z[keep]
            X = np.c_[(uu - K[0, 2]) / K[0, 0] * z, (vv - K[1, 2]) / K[1, 1] * z, z]
            P = X @ T[:3, :3].T + T[:3, 3]
            P = P[P[:, 2] > surface_h - 0.02]
            if len(P) < min_px // 2:
                continue
            long, short = _extents(P)
            # The 5-95 % span under-reads a uniformly filled footprint by ~10 %.
            long, short = long / 0.9, short / 0.9
            if "long" in prior:
                votes.append((det["label"], "long", long / prior["long"]))
            if "short" in prior:
                votes.append((det["label"], "short", short / prior["short"]))
    return votes


def estimate_scale_correction(recon: Reconstruction, detections: list[list[dict]], stride: int,
                              surface_h: float, floor_h: float | None = None) -> dict:
    """Factor to multiply the current units by to make them metres, plus the evidence."""
    votes = object_votes(recon, detections, stride, surface_h)
    report: dict = {"votes": len(votes)}
    if votes:
        ratios = np.array([v[2] for v in votes])
        # Per-class medians first, so one class with many detections (laptops) cannot dominate.
        per_class = {}
        for lab in sorted({v[0] for v in votes}):
            r = np.array([v[2] for v in votes if v[0] == lab])
            per_class[lab] = {"n": int(len(r)), "measured_over_true": round(float(np.median(r)), 3)}
        report["per_class"] = per_class
        class_meds = np.array([c["measured_over_true"] for c in per_class.values()])
        weights = np.array([np.sqrt(c["n"]) for c in per_class.values()])
        order = np.argsort(class_meds)
        cw = np.cumsum(weights[order]) / weights.sum()
        ratio = float(class_meds[order][np.searchsorted(cw, 0.5)])
        report["all_votes_median"] = round(float(np.median(ratios)), 3)
        report["objects_measured_over_true"] = round(ratio, 3)
        report["correction"] = round(1.0 / ratio, 4)
    cam_h = np.median(recon.cam_to_world[:, 2, 3]) - surface_h
    report["camera_above_surface"] = round(float(cam_h), 3)
    report["camera_check_correction_range"] = [round(0.45 / cam_h, 3), round(0.95 / cam_h, 3)]
    if floor_h is not None:
        report["floor_to_surface"] = round(float(surface_h - floor_h), 3)
    return report


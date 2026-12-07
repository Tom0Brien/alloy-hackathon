"""Small geometry helpers shared by every stage.

Conventions
- World frame: metres, z up, floor at z = 0 (after alignment).
- Cameras: OpenCV convention, x right, y down, z forward. Poses are camera-to-world 4x4.
- MuJoCo cameras look down -z with y up, so R_mujoco = R_opencv @ diag(1, -1, -1).
- Quaternions are MuJoCo order (w, x, y, z).
"""

from __future__ import annotations

import numpy as np

CV_TO_GL = np.diag([1.0, -1.0, -1.0])


def homogeneous(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


def project(K: np.ndarray, world_to_cam: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project world points; returns pixel coords (N, 2) and camera-frame depth z (N,)."""
    pc = transform_points(world_to_cam, pts)
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (pc[:, :2] / z[:, None]) * np.array([K[0, 0], K[1, 1]]) + np.array([K[0, 2], K[1, 2]])
    return uv, z


def backproject(K: np.ndarray, depth: np.ndarray, cam_to_world: np.ndarray, stride: int = 1):
    """Depth map (H, W) of z-depth -> world points (M, 3) and their pixel indices (M, 2) as (row, col)."""
    H, W = depth.shape
    rows, cols = np.mgrid[0:H:stride, 0:W:stride]
    z = depth[rows, cols]
    valid = np.isfinite(z) & (z > 0)
    rows, cols, z = rows[valid], cols[valid], z[valid]
    x = (cols + 0.5 - K[0, 2]) / K[0, 0] * z
    y = (rows + 0.5 - K[1, 2]) / K[1, 1] * z
    pts = transform_points(cam_to_world, np.stack([x, y, z], axis=1))
    return pts, np.stack([rows, cols], axis=1)


def intrinsics_from_fovy(fovy_deg: float, width: int, height: int) -> np.ndarray:
    f = 0.5 * height / np.tan(np.deg2rad(fovy_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


def fovy_from_intrinsics(K: np.ndarray, height: int) -> float:
    return float(np.rad2deg(2 * np.arctan(0.5 * height / K[1, 1])))


def scale_intrinsics(K: np.ndarray, sx: float, sy: float) -> np.ndarray:
    K2 = K.copy()
    K2[0] *= sx
    K2[1] *= sy
    return K2


def look_at(eye: np.ndarray, target: np.ndarray, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """OpenCV camera-to-world pose looking from eye to target."""
    z = np.asarray(target, float) - np.asarray(eye, float)
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, [0, 1, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return homogeneous(np.stack([x, y, z], axis=1), np.asarray(eye, float))


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> (w, x, y, z)."""
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(R).as_quat()
    q = np.array([w, x, y, z])
    return q if q[0] >= 0 else -q


def quat_to_mat(q) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    w, x, y, z = q
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector a to unit vector b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -1 + 1e-9:
        axis = np.cross(a, [1, 0, 0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0, 1, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def cam_pose_cv_to_mujoco(cam_to_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV cam-to-world -> (pos, quat) for a MuJoCo camera."""
    R = cam_to_world[:3, :3] @ CV_TO_GL
    return cam_to_world[:3, 3].copy(), mat_to_quat(R)


def mujoco_cam_to_cv(pos: np.ndarray, xmat: np.ndarray) -> np.ndarray:
    """MuJoCo camera world pose (pos, 3x3 xmat) -> OpenCV cam-to-world."""
    return homogeneous(np.asarray(xmat).reshape(3, 3) @ CV_TO_GL, np.asarray(pos))


def write_ply(path, pts: np.ndarray, colors: np.ndarray | None = None) -> None:
    """Binary little-endian PLY point cloud."""
    pts = np.asarray(pts, np.float32)
    n = len(pts)
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}",
              "property float x", "property float y", "property float z"]
    if colors is not None:
        header += ["property uchar red", "property uchar green", "property uchar blue"]
        dtype = np.dtype([("p", "<f4", 3), ("c", "u1", 3)])
        data = np.empty(n, dtype)
        data["p"] = pts
        data["c"] = np.asarray(colors, np.uint8)
    else:
        dtype = np.dtype([("p", "<f4", 3)])
        data = np.empty(n, dtype)
        data["p"] = pts
    header.append("end_header")
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode())
        f.write(data.tobytes())


def read_ply(path) -> tuple[np.ndarray, np.ndarray | None]:
    import trimesh

    cloud = trimesh.load(path, process=False)
    colors = None
    if getattr(cloud, "colors", None) is not None and len(cloud.colors):
        colors = np.asarray(cloud.colors)[:, :3]
    elif hasattr(cloud, "visual") and hasattr(cloud.visual, "vertex_colors"):
        colors = np.asarray(cloud.visual.vertex_colors)[:, :3]
    return np.asarray(cloud.vertices), colors

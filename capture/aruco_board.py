"""Metric registration for the printed 6 by 4, row-major DICT_4X4_50 board."""
import base64
from dataclasses import dataclass
import math

import cv2
import numpy as np


DEFAULT_PITCH_MM = 65


def board_pitch(value):
    if type(value) not in (int, float) or not 1 <= value <= 500:
        raise ValueError("Marker center spacing must be between 1 and 500 mm.")
    return value


@dataclass
class Registration:
    inverse: np.ndarray
    size: tuple
    count: int
    score: float
    center: np.ndarray

    def project(self, landmark):
        if not landmark:
            return None
        xy = np.array([landmark["u"], landmark["v"]], dtype=float) / 1000
        if not np.all((xy >= 0) & (xy <= 1)):
            return None
        pixel = xy * self.size
        point = self.inverse @ [*pixel, 1]
        # Reject points near or beyond the plane's vanishing line.
        denominator = self.inverse[2] @ [*self.center, 1]
        if point[2] / denominator < 0.2:
            return None
        return point[:2] / point[2]


def board_map(image, reg, pitch_mm, reference):
    """Orthographic tabletop view with the same orientation and scale across cameras."""
    side = 800
    span_cm = max(16*pitch_mm/10, 1.6*max(reference.values(), default=0))
    scale = (side-1)/span_cm
    cx, cy = 2.5*pitch_mm/10, -1.5*pitch_mm/10
    matrix = np.array([[scale, 0, (side-1)/2-scale*cx],
                       [0, -scale, (side-1)/2+scale*cy], [0, 0, 1.]])
    encoded = base64.b64decode(image.split(",", 1)[1], validate=True)
    raw = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    view = cv2.warpPerspective(raw, matrix @ reg.inverse, (side, side), borderValue=(75, 75, 75))
    mapped = Registration(np.linalg.inv(matrix), (side-1, side-1), reg.count, reg.score,
                          np.array([(side-1)/2, (side-1)/2]))
    return view, mapped


def circle_rim(views, frames, desk):
    """Require agreeing, independently detected rim arcs in registered camera views."""
    reg = frames.get(desk["frame"])
    if reg is None or len(views) < 2:
        return None
    center = reg.project(desk["center"])
    right, back = reg.project(desk["right"]), reg.project(desk["back"])
    if any(point is None for point in (center, right, back)):
        return None
    approx_radius = np.median([np.linalg.norm(p-center) for p in (right, back)])
    if approx_radius < 2:
        return None
    scale = abs(reg.inverse[0,0])  # cm per pixel in every board map
    radius = approx_radius/scale
    low, high = max(12, int(.60*radius)), min(views[0].shape[0]//2, int(1.5*radius))
    if high <= low:
        return None
    candidates = []
    for view in views:
        gray = cv2.medianBlur(cv2.cvtColor(view, cv2.COLOR_BGR2GRAY), 7)
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1.5, 35, param1=90,
                                   param2=60, minRadius=low, maxRadius=high)
        if circles is None:
            continue
        for x, y, r in circles[0,:4]:
            xy = (reg.inverse @ [x,y,1])[:2]
            if np.linalg.norm(xy-center) < .5*approx_radius:
                candidates.append(np.array([*xy, r*scale]))
                break
    if len(candidates) < 2:
        return None
    candidates = np.asarray(candidates)
    # A competing desk edge or an occluding object may win in one camera.
    errors = np.linalg.norm(candidates[:,None,:]-candidates[None,:,:], axis=2)
    agree = errors <= max(1.2, .09*approx_radius)
    best = agree[np.argmax(agree.sum(axis=1))]
    if best.sum() < max(2, len(candidates)/2):
        return None
    return np.median(candidates[best], axis=0)


def landmark_grid(view):
    height, width = view.shape[:2]
    overlay = view.copy()
    for value in range(100, 1000, 100):
        x = round(value*(width-1)/1000)
        y = round(value*(height-1)/1000)
        cv2.line(overlay, (x,0), (x,height-1), (255,235,145), 1)
        cv2.line(overlay, (0,y), (width-1,y), (255,235,145), 1)
    view = cv2.addWeighted(overlay, .55, view, .45, 0)
    for value in range(100, 1000, 100):
        x = round(value*(width-1)/1000)
        y = round(value*(height-1)/1000)
        for location in [(x+1,15), (1,y-2)]:
            for color, thickness in [((0,0,0),3), ((255,255,255),1)]:
                cv2.putText(view, str(value), location, cv2.FONT_HERSHEY_SIMPLEX,
                            .45, color, thickness, cv2.LINE_AA)
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", view)[1]).decode()


def inspect_frame(image, pitch_mm=DEFAULT_PITCH_MM):
    """Return a valid plane when possible, plus the number of recognized board IDs."""
    encoded = base64.b64decode(image.split(",", 1)[1], validate=True)
    gray = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
    if gray is None:
        raise ValueError("Could not decode a capture frame.")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(gray)
    detected = len({int(tag) for tag in ids.ravel() if tag < 24}) if ids is not None else 0
    if detected < 3:
        return None, detected
    world, pixels, seen = [], [], set()
    for tag, quad in zip(ids.ravel(), corners):
        if tag >= 24:
            continue
        if tag in seen:
            return None, detected
        seen.add(tag)
        # The diagonals intersect at the projected center even in oblique views.
        a, b, c, d = np.column_stack((quad[0], np.ones(4)))
        point = np.cross(np.cross(a, c), np.cross(b, d))
        if abs(point[2]) < 1e-8:
            continue
        pixels.append(point[:2] / point[2])
        world.append([tag % 6, -(tag // 6)])
    grid = np.asarray(world, np.float32)
    tag_count = len(grid)
    if tag_count < 3 or cv2.contourArea(cv2.convexHull(grid)) < 1:
        return None, detected
    if tag_count < 6:
        # With few centers, the printed square corners supply independent constraints.
        # ArUco returns corners in marker order even when the camera is upside down.
        half = 25 / (2*65)
        offsets = np.float32([[-half,half],[half,half],[half,-half],[-half,-half]])
        grid = (grid[:,None,:]+offsets).reshape(-1,2)
        pixels = np.vstack([quad[0] for tag,quad in zip(ids.ravel(),corners) if tag < 24])
    world = grid * (pitch_mm / 10)
    pixels = np.asarray(pixels, np.float32)
    height, width = gray.shape
    matrix, mask = cv2.findHomography(world, pixels, cv2.RANSAC, max(2.5, max(gray.shape)*0.003))
    if matrix is None:
        return None, detected
    keep = mask.ravel().astype(bool)
    count = int(keep.sum())
    if tag_count < 6:
        if not np.all(keep.reshape(-1,4).sum(axis=1) >= 3):
            return None, detected
        count = tag_count
    elif count < max(6, len(world)*0.65) or cv2.contourArea(cv2.convexHull(grid[keep])) < 2:
        return None, detected
    area = cv2.contourArea(cv2.convexHull(pixels[keep]))
    if area < 0.002 * width * height or np.linalg.cond(matrix) > 1e9:
        return None, detected
    return Registration(np.linalg.inv(matrix), (width-1, height-1), count,
                        count * math.sqrt(area / (width*height)), pixels[keep].mean(axis=0)), detected


def apply_registration(draft, frames, reference, rim=None):
    """Register footprint observations into desk XY; move connected parts together."""
    placed = set()
    def project(mark, key):
        reg = frames.get(mark["frame"])
        return reg.project(mark[key]) if reg else None

    desk = draft.get("desk_landmarks")
    if not desk:
        return placed
    center, right, back = (project(desk, key) for key in ("center", "right", "back"))
    circular = draft.get("round_table", False) and draft["desktop_shape"] == "cylinder"
    if circular and rim is not None:
        center = rim[:2]
        radius = depth_radius = rim[2]
        basis = np.eye(2)  # A circle has no preferred yaw. Keep the board axes.
    else:
        if any(p is None for p in (center, right, back)):
            return placed
        x_axis = right - center
        radius = np.linalg.norm(x_axis)
        if radius < 2:
            return placed
        x_axis /= radius
        y_axis = np.array([-x_axis[1], x_axis[0]])
        rear = back - center
        depth_radius = rear @ y_axis
        if depth_radius < 2 or abs(rear @ x_axis) > .45 * depth_radius:
            return placed
        basis = np.array([x_axis, y_axis])
        if circular:
            radius = depth_radius = (radius + depth_radius)/2
    if circular and len(reference) == 1:
        radius = depth_radius = next(iter(reference.values()))/2
    for name, size in (("desk_width_cm", 2*radius), ("desk_depth_cm", 2*depth_radius)):
        draft[name] = reference.get(name, round(float(size), 2))
    offset = np.array([draft["desk_width_cm"], draft["desk_depth_cm"]]) / 2
    observations = {}
    for mark in draft["object_landmarks"]:
        foot = project(mark, "foot")
        if foot is not None:
            observations.setdefault(mark["name"], []).append((foot, project(mark, "axis")))
    children = {}
    for link in draft["attachments"]:
        children.setdefault(link["parent"], []).append(link["child"])
    linked_children = {link["child"] for link in draft["attachments"]}
    parts = {p["name"]: p for p in draft["objects"]}
    for item in [*draft["laptops"], *draft["objects"]]:
        name = item["name"]
        marks = observations.get(name)
        if not marks or name in linked_children or not item.get("tabletop_item", True):
            continue
        foot = np.median([p for p, _ in marks], axis=0)
        xy = basis @ (foot - center) + offset
        old = np.array([item["x"], item["y"]])
        offsets = [a-p for p, a in marks if a is not None]
        axis = foot + np.median(offsets, axis=0) if offsets else None
        old_yaw = item["yaw"]
        if axis is not None and np.linalg.norm(axis - foot) > 1:
            direction = basis @ (axis - foot)
            item["yaw"] = math.degrees(math.atan2(direction[1], direction[0]))
            if "opening_degrees" in item:
                item["yaw"] -= 90
        item["x"], item["y"] = map(float, xy)
        placed.add(name)
        # Apply the same rigid motion to connected generic components.
        turn = math.radians(item["yaw"] - old_yaw)
        c, s = math.cos(turn), math.sin(turn)
        rotation = np.array([[c, -s], [s, c]])
        pending = list(children.get(name, []))
        while pending:
            child = pending.pop()
            if child in placed or child not in parts:
                continue
            part = parts[child]
            part["x"], part["y"] = map(float, xy + rotation @ (np.array([part["x"], part["y"]]) - old))
            part["yaw"] += item["yaw"] - old_yaw
            placed.add(child)
            pending.extend(children.get(child, []))
    return placed

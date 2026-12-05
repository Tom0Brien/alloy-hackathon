"""Orthographic views of the collision primitives, using the USD export transforms."""
import base64
import colorsys
import io
import math

import numpy as np
from PIL import Image, ImageDraw


def surfaces(part, segments=32):
    w, d, h = (part[k] / 2 for k in ("width", "depth", "height"))
    if part["shape"] == "cylinder":
        ring = [(w * math.cos(i * math.tau / segments), d * math.sin(i * math.tau / segments)) for i in range(segments)]
    else:
        ring = [(-w, -d), (w, -d), (w, d), (-w, d)]
    tilt, yaw = map(math.radians, (part["tilt"], part["yaw"]))
    def world(x, y, z):
        v = y * math.cos(tilt) - z * math.sin(tilt)
        return (part["x"] + x * math.cos(yaw) - v * math.sin(yaw),
                part["y"] + x * math.sin(yaw) + v * math.cos(yaw),
                part["z"] + y * math.sin(tilt) + z * math.cos(tilt))
    bottom, top = [[world(x, y, z) for x, y in ring] for z in (-h, h)]
    return [bottom, top] + [[bottom[i-1], bottom[i], top[i], top[i-1]] for i in range(len(ring))]


DESKTOP_THICKNESS = 3  # cm, matching the USD writer


def scene_parts(scene):
    width, depth = (scene[k] for k in ("desk_width_cm", "desk_depth_cm"))
    desk = dict(name="Desktop", shape=scene["desktop_shape"], width=width, depth=depth,
                height=DESKTOP_THICKNESS, x=width/2, y=depth/2, z=-DESKTOP_THICKNESS/2, yaw=0, tilt=0)
    return [desk, *scene["objects"]]


# Centimetres. Permit numerical noise when two surfaces meet.
CONTACT_TOLERANCE = 0.01


def directions(vectors):
    """Unique nonzero unit axes, treating opposite directions as equivalent."""
    lengths = np.linalg.norm(vectors, axis=1)
    unit = vectors[lengths > 1e-9] / lengths[lengths > 1e-9, None]
    signs = np.sign(unit[np.arange(len(unit)), np.argmax(abs(unit), axis=1)])
    return np.unique(np.round(unit * signs[:, None], 10), axis=0)


def collision_hull(part):
    # Tight inscribed prisms for elliptical cylinders. Use both end rings so
    # tilted parts have exactly the same centres and rotations as the USD.
    bottom, top = np.asarray(surfaces(part, segments=96)[:2])
    vertices = np.concatenate([bottom, top])
    rim = np.roll(bottom, -1, axis=0) - bottom
    vertical = top[0] - bottom[0]
    edges = directions(np.vstack([rim, vertical]))
    normals = directions(np.vstack([vertical, np.cross(rim, vertical)]))
    return vertices, edges, normals


def hulls_overlap(first, second, tolerance):
    verts, edges, normals = first
    other, other_edges, other_normals = second
    def separated(axes):
        a, b = verts @ axes.T, other @ axes.T
        return np.any((a.max(axis=0) <= b.min(axis=0) + tolerance) |
                      (b.max(axis=0) <= a.min(axis=0) + tolerance))

    if (np.any(verts.max(axis=0) <= other.min(axis=0) + tolerance) or
            np.any(other.max(axis=0) <= verts.min(axis=0) + tolerance)):
        return False
    if separated(np.vstack([normals, other_normals])):
        return False
    cross = directions(np.cross(edges[:, None], other_edges).reshape(-1, 3))
    return not len(cross) or not separated(cross)


class TabletopBoundary:
    """Half-planes in cm, relative to the tabletop centre."""

    def __init__(self, scene):
        self.center = np.array([scene["desk_width_cm"], scene["desk_depth_cm"]]) / 2
        if not np.all(np.isfinite(self.center) & (self.center > 0)):
            raise ValueError("Tabletop dimensions must be finite and positive.")
        if scene["desktop_shape"] == "box":
            self.normals = np.array([(1, 0), (-1, 0), (0, 1), (0, -1)])
            self.limits = self.center[[0, 0, 1, 1]]
        else:
            # Use an inscribed ellipse approximation. The rounding error for
            # desk-sized outlines is smaller than the contact tolerance.
            target = math.pi * math.sqrt(max(self.center)) / math.sqrt(CONTACT_TOLERANCE)
            sides = max(32, min(4096, math.ceil(target)))
            angles = (np.arange(sides) + 0.5) * math.tau / sides
            normals = np.column_stack([np.cos(angles), np.sin(angles)]) / self.center
            lengths = np.linalg.norm(normals, axis=1)
            self.normals = normals / lengths[:, None]
            self.limits = math.cos(math.pi / sides) / lengths

    def center_limits(self, part):
        """Inset each edge by the exact projected half-extent of this primitive."""
        yaw, tilt = map(math.radians, (part["yaw"], part["tilt"]))
        along = self.normals @ [math.cos(yaw), math.sin(yaw)]
        across = self.normals @ [-math.sin(yaw), math.cos(yaw)]
        w = along * part["width"] / 2
        d = across * math.cos(tilt) * part["depth"] / 2
        h = across * math.sin(tilt) * part["height"] / 2
        radial = np.hypot(w, d) if part["shape"] == "cylinder" else abs(w) + abs(d)
        return self.limits - radial - abs(h) + CONTACT_TOLERANCE

    def fits(self, xy, limits):
        return np.all(self.normals @ (xy - self.center) <= limits + 1e-10)

    def move_inside(self, xy, limits):
        # Shapes are centrally symmetric: if they cannot fit at the centre
        # in this orientation, translation alone cannot make them fit.
        if np.any(limits < 0) or self.fits(xy, limits):
            return xy
        offset = xy - self.center
        projections = self.normals @ offset
        forward = projections > 0
        fraction = np.min(limits[forward] / projections[forward])
        return self.center + fraction * offset


def separate_loose_items(scene, loose_names):
    """Bring loose items inside the rim, then try nearby collision-free positions."""
    objects = scene["objects"]
    linked = {a[k] for a in scene["attachments"] for k in ("parent", "child")}
    hulls = {o["name"]: collision_hull(o) for o in objects}
    boundary = TabletopBoundary(scene)
    moves = {}
    for obj in sorted(objects, key=lambda o: o["width"] * o["depth"]):
        name = obj["name"]
        if name not in loose_names or name in linked:
            continue
        verts, edges, normals = hulls[name]
        others = [h for n, h in hulls.items() if n != name]
        xy = np.array([obj["x"], obj["y"]])
        limits = boundary.center_limits(obj)
        inside_xy = boundary.move_inside(xy, limits)
        if not np.array_equal(inside_xy, xy):
            verts = verts + np.append(inside_xy - xy, 0)
            obj["x"], obj["y"] = map(float, inside_xy)
            hulls[name] = (verts, edges, normals)
            moves[name] = (obj["x"], obj["y"])
        if not any(hulls_overlap(hulls[name], h, CONTACT_TOLERANCE) for h in others):
            continue
        # Never move by more than the object's narrower dimension or 10 cm.
        limit = min(obj["width"], obj["depth"], 10)
        resolved = False
        for distance in np.arange(0.5, limit + 1e-9, 0.5):
            for angle in np.arange(16) * math.tau / 16:
                delta = distance * np.array([math.cos(angle), math.sin(angle), 0])
                shifted = verts + delta
                if not boundary.fits(inside_xy + delta[:2], limits):
                    continue
                candidate = (shifted, edges, normals)
                if any(hulls_overlap(candidate, h, CONTACT_TOLERANCE) for h in others):
                    continue
                obj["x"] += float(delta[0])
                obj["y"] += float(delta[1])
                hulls[name] = candidate
                moves[name] = (obj["x"], obj["y"])
                resolved = True
                break
            if resolved:
                break
    return moves


def geometry_report(scene):
    hulls = {}
    intersections = []
    for part in scene_parts(scene):
        hull = collision_hull(part)
        for name, other in hulls.items():
            if hulls_overlap(hull, other, CONTACT_TOLERANCE):
                intersections.append((name, part["name"]))
        hulls[part["name"]] = hull

    overhangs = []
    boundary = TabletopBoundary(scene)
    for part in scene["objects"]:
        if not boundary.fits([part["x"], part["y"]], boundary.center_limits(part)):
            overhangs.append(f'{part["name"]} extends outside the tabletop boundary')

    attachment_errors = []
    for link in scene.get("attachments", []):
        child, parent = link["child"], link["parent"]
        if child not in hulls or parent not in hulls:
            attachment_errors.append(f"Missing part in attachment {child} to {parent}")
        elif not hulls_overlap(hulls[child], hulls[parent], -0.1):
            attachment_errors.append(f"{child} is attached to {parent} but their surfaces are apart")
    return intersections, attachment_errors, overhangs


def geometry_checks(scene):
    intersections, attachment_errors, overhangs = geometry_report(scene)
    return intersections, overhangs + attachment_errors


def scene_intersections(scene):
    return geometry_checks(scene)[0]


def render_scene(scene):
    parts = scene_parts(scene)
    palette = [(188, 178, 157)] + [tuple(int(255*v) for v in colorsys.hsv_to_rgb(
        (i * 0.618 + 0.55) % 1, 0.62, 0.86)) for i in range(len(parts)-1)]
    image = Image.new("RGB", (1080, 390 + 20 * math.ceil(len(parts)/3)), "white")
    draw = ImageDraw.Draw(image)
    for column, (title, az, elev) in enumerate([("Top (+Y up)",0,90), ("Front (+Z up)",0,0),
                                                ("Oblique",35,27)]):
        a, e = map(math.radians, (az,elev))
        def project(point):
            x,y,z = point
            v = x*math.sin(a) + y*math.cos(a)
            return (x*math.cos(a)-y*math.sin(a), -(v*math.sin(e)+z*math.cos(e)),
                    v*math.cos(e)-z*math.sin(e))
        faces = [(i, [project(v) for v in face]) for i,p in enumerate(parts) for face in surfaces(p)]
        xs,ys,_ = zip(*(v for _,face in faces for v in face))
        scale = min(330/max(max(xs)-min(xs), 1), 330/max(max(ys)-min(ys), 1))
        cx,cy = (max(xs)+min(xs))/2, (max(ys)+min(ys))/2
        panel = np.full((370,360,3),255,dtype=np.uint8)
        depth_buffer = np.full((370,360),float("inf"))
        for i,face in faces:
            polygon = np.array([(180+(x-cx)*scale,195+(y-cy)*scale,z) for x,y,z in face])
            normal = np.cross(polygon[1]-polygon[0],polygon[2]-polygon[0])
            if abs(normal[2]) < 1e-8:
                continue
            mask = Image.new("1",(360,370))
            ImageDraw.Draw(mask).polygon([tuple(v[:2]) for v in polygon],fill=1)
            yy,xx = np.nonzero(np.asarray(mask))
            x0,y0,z0 = polygon[0]
            depth = z0-((xx-x0)*normal[0]+(yy-y0)*normal[1])/normal[2]
            visible = depth < depth_buffer[yy,xx]
            yy,xx = yy[visible],xx[visible]
            depth_buffer[yy,xx] = depth[visible]
            shade = 0.83 + 0.17*abs(normal[2])/np.linalg.norm(normal)
            panel[yy,xx] = np.asarray(palette[i])*shade
        image.paste(Image.fromarray(panel),(column*360,0))
        draw.text((column*360+12,8),title,fill="black")
    for i,p in enumerate(parts):
        x, y = 10+(i%3)*360, 375+(i//3)*20
        draw.rectangle((x,y,x+12,y+12),fill=palette[i])
        draw.text((x+18,y),p["name"][:46],fill="black")
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()

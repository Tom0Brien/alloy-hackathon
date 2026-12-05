"""Orthographic views of the collision primitives, using the USD export transforms."""
import base64
import colorsys
import io
import math

import numpy as np
from PIL import Image, ImageDraw


def surfaces(part):
    w, d, h = (part[k] / 2 for k in ("width", "depth", "height"))
    if part["shape"] == "cylinder":
        ring = [(w * math.cos(i * math.tau / 32), d * math.sin(i * math.tau / 32)) for i in range(32)]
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


def render_scene(scene):
    width, depth = (scene[k] for k in ("desk_width_cm", "desk_depth_cm"))
    desk = dict(name="Desktop", shape=scene["desktop_shape"], width=width, depth=depth,
                height=3, x=width/2, y=depth/2, z=-1.5, yaw=0, tilt=0)
    parts = [desk, *scene["objects"]]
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

# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy", "pillow", "opencv-python==4.13.0.92", "ultralytics>=8.3,<9"]
# ///
"""Launch the single-pass 3D scene editor with uv run capture/overlay_server.py."""
import json
import math
import os
import re
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError, URLError

from aruco_board import DEFAULT_PITCH_MM, apply_registration, board_pitch, inspect_frame, landmark_grid, board_map, circle_rim
from footprints import measure_footprints
from scene_review import geometry_report, separate_loose_items, surfaces
from server import Handler, ROOT, api_key, ask_vision, desk_reference, laptop_parts, PROMPT, SCHEMA, record, numbers

PORT = int(os.environ.get("OVERLAY_PORT", "8766"))


def check_scene(scene):
    intersections, attachments, overhangs = geometry_report(scene)
    return {"errors": attachments + [f"{a} overlaps {b}" for a, b in intersections],
            "warnings": overhangs}


PIXEL = record(numbers("u v"))
FRAME = {"type": "integer"}
NULL = {"type": "null"}
DESK_POINTS = record({"frame": FRAME, "center": PIXEL, "right": PIXEL, "back": PIXEL})
OBJECT_POINTS = record({"name": {"type": "string"}, "frame": FRAME, "foot": PIXEL,
                        "axis": {"anyOf": [PIXEL, NULL]}})
MARKED_SCHEMA = record({**SCHEMA["properties"], "round_table": {"type":"boolean"},
                        "reference_items": {"type": "array", "items": {"type": "string"}}, "desk_landmarks": {"anyOf": [DESK_POINTS, NULL]},
                        "object_landmarks": {"type": "array", "items": OBJECT_POINTS}})

LANDMARK_PROMPT = """
Use original camera views to identify items, screen tilt and height. Exclude the printed board. In reference_items list any draft names used for the fiducial sheet or its tags.
For ALL planar landmarks use ONLY the numbered square BOARD MAPS. These are rectified top views;
grid coordinates u increase from 0 at left to 1000 at right, v from 0 at top to 1000 at bottom.
All maps show exactly the same tabletop coordinates regardless of which way the camera faces.
Use the grid labels and interpolate. Raised objects can look stretched across these maps;
mark only their contact footprint. For a bottle use its BOTTOM, where it touches the paper.
For a mouse use the center of its bottom footprint. For a laptop use the center of the
KEYBOARD BASE and for its axis mark the midpoint of the keyboard edge that touches the screen
hinge. Verify orientation using the keyboard, trackpad and original views. Never use the lid
center or trackpad edge as the hinge. For a pen mark an axis along its length.
For each object or laptop, return one object_landmarks record per distinct numbered board map
in which you can see its base reliably. Omit occluded bases. Use its exact draft name.
Axis may be null. Positions of each object's base should agree across maps. Check which side
of the keyboard each object occupies from the user's typing position before submitting.
Set round_table true only for a circular tabletop. Derive shape on the board maps. Give center
and right/back rim midpoints on the best map. For a circle, right is map-right, back is map-up.
For a rectangular/oval desk align to its edges/axes with a right-handed desk frame.
Use these same desk axes for draft estimates where known. If the rim is unobservable return null."""


def reconstruct(images, reference, key, pitch_mm=DEFAULT_PITCH_MM):
    scans = [inspect_frame(image, pitch_mm) for image in images]
    frames = {i: cal for i, (cal, _) in enumerate(scans, 1) if cal is not None}
    instruction = (PROMPT + " All supplied frames show ONE stationary workstation from different "
        "angles. Locate the most elevated clear view among them. Anchor tabletop XY to that view. "
        "Use other frames to resolve occlusions, heights, lid angle and identities. Return each "
        "physical item once. For a pen lying flat use a long thin box whose local width runs along "
        "the shaft. For a can use an upright cylinder. Estimate the scene once for interactive editing.")
    if reference:
        instruction += " Use these measured dimensions in cm: " + json.dumps(reference)
    content = [{"type": "input_text", "text": instruction + (LANDMARK_PROMPT if frames else
                " Exclude any printed calibration board and its markers from the scene.")}]
    maps = {}
    mapped_frames = {}
    for i, image in enumerate(images, 1):
        content.append({"type": "input_image", "image_url": image})
        if i in frames:
            maps[i], mapped_frames[i] = board_map(image, frames[i], pitch_mm, reference)
    for i, view in maps.items():
        content.append({"type": "input_text", "text": f"BOARD MAP {i} (landmark coordinates)"})
        content.append({"type": "input_image", "image_url": landmark_grid(view)})
    draft = ask_vision(key, content, MARKED_SCHEMA if frames else SCHEMA)
    draft.update(reference)
    rim = None
    if draft.get("round_table") and draft["desktop_shape"] == "cylinder" and draft.get("desk_landmarks"):
        rim = circle_rim(list(maps.values()), mapped_frames, draft["desk_landmarks"])
    silhouettes = measure_footprints(images, frames, mapped_frames, draft, rim)
    placed = apply_registration(draft, mapped_frames, reference, rim) if frames else set()
    scene = {k:draft[k] for k in ("desk_width_cm","desk_depth_cm","desktop_shape")}
    objects, loose, excluded = [], set(), set()
    for item in draft["objects"]:
        obj = dict(item)
        if (not obj.pop("tabletop_item") or obj["z"] < 0 or obj["name"] in draft.get("reference_items", []) or
                (frames and re.search(r"aruco|checkerboard|calibration|marker.?board", obj["name"], re.I))):
            excluded.add(obj["name"])
            continue
        if obj.pop("rests_on_table"):
            tilt = math.radians(obj["tilt"])
            obj["z"] = (abs(math.cos(tilt))*obj["height"]+abs(math.sin(tilt))*obj["depth"])/2
            loose.add(obj["name"])
        objects.append(obj)
    links = [a for a in draft["attachments"] if a["child"] not in excluded and a["parent"] not in excluded]
    for laptop in draft["laptops"]:
        base, lid = laptop_parts(laptop)
        objects.extend([base,lid])
        links.append(dict(child=lid["name"],parent=base["name"],kind="hinged"))
    scene.update(objects=objects, attachments=links)
    separate_loose_items(scene, loose - placed)
    desk = dict(name="Desktop",shape=scene["desktop_shape"], width=scene["desk_width_cm"],
                depth=scene["desk_depth_cm"],height=3)
    # Object-local meshes are transformed by the browser using the same poses as the USD.
    meshes = [surfaces(dict(p,x=0,y=0,z=0,yaw=0,tilt=0)) for p in [desk,*objects]]
    names = ({obj["name"] for obj in draft["objects"]} - excluded) | {lap["name"] for lap in draft["laptops"]}
    calibration = dict(silhouettes=silhouettes, rim_measured=rim is not None, frames=list(frames), detected=max(count for _, count in scans), positioned=sorted(names & placed), estimated=sorted(names - placed))
    return dict(scene=scene, meshes=meshes, calibration=calibration, **check_scene(scene))


class SceneHandler(Handler):
    def do_GET(self):
        if self.path == "/video.js":
            self.send_response(200)
            self.send_header("Content-Type","text/javascript")
            self.end_headers()
            self.wfile.write((ROOT/"video.js").read_bytes())
            return
        super().do_GET()

    def do_POST(self):
        host = self.headers.get("Host")
        if host not in {f"localhost:{PORT}", f"127.0.0.1:{PORT}"} or self.headers.get("Origin") != f"http://{host}":
            return self.reply(403, {"error":"Open the local 3D editor."})
        try:
            n = int(self.headers.get("Content-Length",0))
            if not 0 < n <= 12_000_000:
                return self.reply(413, {"error":"Capture is too large or empty."})
            body = json.loads(self.rfile.read(n))
            if self.path == "/check":
                result = check_scene(body)
            elif self.path in ("/generate", "/marker-frames"):
                images = body["images"]
                if not isinstance(images,list) or not 1 <= len(images) <= 6 or not all(
                        isinstance(s,str) and re.fullmatch(r"data:image/jpeg;base64,[A-Za-z0-9+/]+=*",s) for s in images):
                    raise ValueError("Provide one to six JPEG frames.")
                if self.path == "/marker-frames":
                    scores = [reg.score if reg else 0 for reg, _ in map(inspect_frame, images)]
                    return self.reply(200, {"scores": scores})
                pitch = board_pitch(body.get("pitch_mm", DEFAULT_PITCH_MM))
                key = api_key()
                if not key:
                    return self.reply(503, {"error":"Set OPENAI_API_KEY in the repository .env."})
                result = reconstruct(images,desk_reference(body.get("reference",{})),key,pitch)
            else:
                return self.reply(404, {"error":"Unknown scene endpoint."})
            self.reply(200,result)
        except HTTPError as exc:
            self.reply(502, {"error":f"Vision request failed (HTTP {exc.code})."})
        except (URLError, TimeoutError):
            self.reply(502, {"error":"Vision request timed out or could not connect."})
        except (TypeError, ValueError, KeyError) as exc:
            self.reply(400, {"error":str(exc)})


if __name__ == "__main__":
    os.chdir(ROOT / "overlay")
    print(f"Open http://127.0.0.1:{PORT}/", flush=True)
    ThreadingHTTPServer(("127.0.0.1",PORT),SceneHandler).serve_forever()

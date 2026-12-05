"""Launch the single-pass 3D scene editor with python3 capture/overlay_server.py."""
import json
import math
import os
import re
import subprocess
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError, URLError

from scene_review import geometry_report, separate_loose_items, surfaces
from server import Handler, ROOT, api_key, ask_vision, desk_reference, laptop_parts, save_scene, start_run, PROMPT, SCHEMA

PORT = int(os.environ.get("OVERLAY_PORT", "8766"))


def check_scene(scene):
    intersections, attachments, overhangs = geometry_report(scene)
    return {"errors": attachments + [f"{a} overlaps {b}" for a, b in intersections],
            "warnings": overhangs}


def reconstruct(images, reference, key):
    instruction = (PROMPT + " All supplied frames show ONE stationary workstation from different "
        "angles. Locate the most elevated clear view among them. Anchor tabletop XY to that view. "
        "Use other frames to resolve occlusions, heights, lid angle and identities. Return each "
        "physical item once. For a pen lying flat use a long thin box whose local width runs along "
        "the shaft. For a can use an upright cylinder. Estimate the scene once for interactive editing.")
    if reference:
        instruction += " Use these measured dimensions in cm: " + json.dumps(reference)
    draft = ask_vision(key, [{"type":"input_text","text":instruction},
        *[{"type":"input_image","image_url":image} for image in images]], SCHEMA)
    draft.update(reference)
    scene = {k:draft[k] for k in ("desk_width_cm","desk_depth_cm","desktop_shape")}
    objects, loose, excluded = [], set(), set()
    for item in draft["objects"]:
        obj = dict(item)
        if not obj.pop("tabletop_item") or obj["z"] < 0:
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
    separate_loose_items(scene, loose)
    desk = dict(name="Desktop",shape=scene["desktop_shape"], width=scene["desk_width_cm"],
                depth=scene["desk_depth_cm"],height=3)
    # Object-local meshes are transformed by the browser using the same poses as the USD.
    meshes = [surfaces(dict(p,x=0,y=0,z=0,yaw=0,tilt=0)) for p in [desk,*objects]]
    return dict(scene=scene, meshes=meshes, **check_scene(scene))


class SceneHandler(Handler):
    def do_GET(self):
        shared = {"/video.js", "/usd_export.js", "/pipeline_panel.js"}  # scripts shared with the capture page
        if self.path.split("?")[0] in shared:
            self.send_response(200)
            self.send_header("Content-Type","text/javascript")
            self.send_header("Cache-Control","no-store")
            self.end_headers()
            self.wfile.write((ROOT/self.path.split("?")[0].lstrip("/")).read_bytes())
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
            elif self.path in ("/api/save", "/api/run"):  # hand the edited scene to the evaluation pipeline
                result = save_scene(body) if self.path == "/api/save" else start_run(body)
            elif self.path == "/generate":
                images = body["images"]
                if not isinstance(images,list) or not 1 <= len(images) <= 6 or not all(
                        isinstance(s,str) and re.fullmatch(r"data:image/jpeg;base64,[A-Za-z0-9+/]+=*",s) for s in images):
                    raise ValueError("Provide one to six JPEG frames.")
                key = api_key()
                if not key:
                    return self.reply(503, {"error":"Set OPENAI_API_KEY in the repository .env."})
                result = reconstruct(images,desk_reference(body.get("reference",{})),key)
            else:
                return self.reply(404, {"error":"Unknown scene endpoint."})
            self.reply(200,result)
        except HTTPError as exc:
            self.reply(502, {"error":f"Vision request failed (HTTP {exc.code})."})
        except (URLError, TimeoutError):
            self.reply(502, {"error":"Vision request timed out or could not connect."})
        except (TypeError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
            self.reply(400, {"error":str(exc)})


if __name__ == "__main__":
    os.chdir(ROOT / "overlay")
    print(f"Open http://127.0.0.1:{PORT}/", flush=True)
    ThreadingHTTPServer(("127.0.0.1",PORT),SceneHandler).serve_forever()

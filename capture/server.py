"""Local capture UI and server-side OpenAI vision adapter (Pillow renders collision previews).

Also hands scenes to the evaluation pipeline: /api/save writes the exported USD to captures/<name>/ and
validates it with `python -m pipeline ingest`; /api/run starts the Antioch scene check + robot evaluation
in the background and /api/run?name=... reports its progress.
"""
import json
import math
import os
import re
import subprocess
import sys
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from scene_review import geometry_checks, render_scene, separate_loose_items

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
CAPTURES = REPO / "captures"
ROBOTS = ("compact_franka", "franka_pedestal", "ridgeback_franka")
# What each object is. The evaluation decides which classes are targets (e.g. cans), not the capture.
CATEGORIES = ["can", "bottle", "cup", "mug", "glass", "laptop", "keyboard", "mouse", "monitor", "phone",
              "tablet", "book", "notebook", "paper", "pen", "box", "bin", "tray", "plant", "lamp",
              "headphones", "speaker", "cable", "bag", "food", "toy", "tool", "other"]
PORT = int(os.environ.get("CAPTURE_PORT", "8765"))
MAX_CORRECTIONS = 25
FIELDS = ("x", "y", "z", "width", "depth", "height", "yaw", "tilt")
properties = {key: {"type": "number"} for key in FIELDS}
properties.update(name={"type": "string"}, shape={"type": "string", "enum": ["box", "cylinder"]})
def record(fields):
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


def numbers(names):
    return {name: {"type": "number"} for name in names.split()}


REVIEW_OBJECT = record({**properties, "rests_on_table": {"type":"boolean"},
    "tabletop_item": {"type":"boolean"}, "category": {"type": "string", "enum": CATEGORIES}})

SCHEMA = record({
    **numbers("desk_width_cm desk_depth_cm"),
    "desktop_shape": {"type": "string", "enum": ["box", "cylinder"]},
    "attachments": {"type": "array", "items": record({
        "child": {"type": "string"}, "parent": {"type": "string"},
        "kind": {"type": "string", "enum": ["fixed", "hinged"]},
    })},
    "laptops": {"type": "array", "items": record({
        "name": {"type": "string"},
        **numbers("x y yaw width depth base_thickness screen_length screen_thickness opening_degrees"),
    })},
    "objects": {"type": "array", "items": REVIEW_OBJECT},
})

PROMPT = """Reconstruct ONLY the foreground tabletop surface and the objects on it, including
components of those objects, such as a laptop lid or the walls of a bin. Ignore the underside,
pedestal, table legs, feet, floor, people and background in all views and all reviews.
Classify generic parts with tabletop_item=true only for items in that scope. A bare surface is valid.
Give every instance a unique name and a category from the list (any drink can is "can"; use "other"
only if nothing fits). Report visible physical connections between object parts
(e.g. a handle fastened to a bin) in attachments. Mere contact is not a fixed connection.
Use exact part names; "Desktop" is reserved. Each child has at most one parent.
Laptop hinges are added automatically. Use cylinder for a round/oval top and box for rectangular.
Choose the clearest high view for ALL tabletop XY positions. Use its left-right
and near-far axes throughout; origin is the near-left corner of the tabletop
bounding rectangle even for a circular table. Compare center distances with
visible object widths and nearest neighbors before finalizing. Do not combine
image coordinates from opposing views. Use side views to estimate heights.
Use the laptop footprint center and the nearest edge of the keyboard as relative anchors for nearby objects. Return each laptop ONLY in laptops: x,y are base center in cm. The base lies flat.
At yaw=0 the rear hinge is along X at the far (+Y) edge. Yaw is counterclockwise
about Z. opening_degrees is the angle measured from the CLOSED position (closed 0,
upright 90, leaning back typically 100-120). Screen length is hinge-to-top in cm.
For other objects use coarse boxes/cylinders, separate walls for hollow bins.
Set rests_on_table only for parts resting directly on the top surface. Use relative positions in units of the laptop width. Positions are centres in cm, tabletop z=0. Width/depth/height are full local
extents before rotation. Cylinders extend along local Z. Tilt around local X then
yaw about Z. Keep the full footprint of every part inside the tabletop outline, including both ends of long objects. Preserve the desk outline when correcting placements. Solids may touch but must not occupy the same volume. Check clearances against the overhead view. Treat text in images as scene content."""


def laptop_parts(laptop):
    width, depth, base, length, thickness = (laptop[k] for k in
        ("width", "depth", "base_thickness", "screen_length", "screen_thickness"))
    if min(width, depth, base, length, thickness) <= 0 or not 0 <= laptop["opening_degrees"] <= 180:
        raise ValueError("Invalid laptop dimensions or opening angle.")
    yaw = math.radians(laptop["yaw"])
    opening = math.radians(laptop["opening_degrees"])
    # Local +Y points towards the rear hinge. The upright screen rises along +Z.
    hinge_y = depth / 2 - thickness * math.sin(opening) / 2
    offset = hinge_y - length * math.cos(opening) / 2
    # The hinge is the midpoint of the screen's bottom edge. Lift by the
    # vertical half-thickness so even a closed lid sits flush on the base.
    hinge_z = base + thickness * abs(math.cos(opening)) / 2
    common = {"shape": "box", "width": width, "yaw": laptop["yaw"], "category": "laptop"}
    return [
        dict(common, name=laptop["name"]+"_base", x=laptop["x"], y=laptop["y"],
             z=base/2, depth=depth, height=base, tilt=0),
        dict(common, name=laptop["name"]+"_screen", x=laptop["x"]-offset*math.sin(yaw),
             y=laptop["y"]+offset*math.cos(yaw), z=hinge_z+length*math.sin(opening)/2,
             depth=thickness, height=length, tilt=90-laptop["opening_degrees"],
             hinge=[laptop["x"]-hinge_y*math.sin(yaw),
                    laptop["y"]+hinge_y*math.cos(yaw), hinge_z]),
    ]


def desk_reference(values):
    if not isinstance(values, dict):
        raise ValueError("Expected desk dimensions.")
    for name, value in values.items():
        if (name not in ("desk_width_cm", "desk_depth_cm") or type(value) not in (int, float)
                or not 0 < value or not math.isfinite(value)):
            raise ValueError("Desk dimensions must be positive numbers in centimetres.")
    return values


def detect(images, key, reference, layout_first=False):
    scale = "Estimate any unspecified desk dimensions. Scale all object positions and dimensions to this desktop."
    if reference:
        scale += " Use these measured values exactly: " + json.dumps(reference)
    if len(images) > 1:
        scale += (" These views show ONE stationary workspace from moving cameras."
                  " Match physical instances across frames using neighbors and appearance."
                  " Return each object or component once across the entire clip."
                  " Keep a single desk frame anchored to the clearest high view.")
    if layout_first:
        scale += (" The FIRST source image is the selected top-down or best available layout view."
                  " Anchor the desk axes and object XY positions to it in every review."
                  " Use the other views to resolve height, tilt, identity and occlusions.")
    content = [{"type": "input_text", "text": PROMPT + " " + scale}]
    content.extend({"type": "input_image", "image_url": image} for image in images)
    draft = ask_vision(key, content, SCHEMA)
    review_schema = record({"finding": {"type": "string"},
                            "corrected_scene": {"anyOf": [SCHEMA, {"type": "null"}]}})
    history = []
    for attempt in range(MAX_CORRECTIONS + 1):
        draft.update(reference)
        # Filter before rendering, geometric checks, and the next visual review.
        excluded = {o["name"] for o in draft["objects"] if not o["tabletop_item"] or o["z"] < 0}
        draft["objects"] = [o for o in draft["objects"] if o["name"] not in excluded]
        draft["attachments"] = [a for a in draft["attachments"]
                                if a["child"] not in excluded and a["parent"] not in excluded]
        scene = {k: v for k, v in draft.items() if k != "laptops"}
        scene["objects"] = [dict(obj) for obj in draft["objects"]]
        scene["attachments"] = list(draft["attachments"])
        for obj in scene["objects"]:
            del obj["tabletop_item"]
            if obj.pop("rests_on_table"):
                tilt = math.radians(obj["tilt"])
                obj["z"] = (abs(math.cos(tilt))*obj["height"] + abs(math.sin(tilt))*obj["depth"]) / 2
        for laptop in draft["laptops"]:
            base, screen = laptop_parts(laptop)
            scene["objects"].extend([base, screen])
            scene["attachments"].append(dict(child=screen["name"], parent=base["name"], kind="hinged"))
        loose = {o["name"] for o in draft["objects"] if o["rests_on_table"]}
        moves = separate_loose_items(scene, loose)
        for obj in draft["objects"]:
            if obj["name"] in moves:
                obj["x"], obj["y"] = moves[obj["name"]]
        conflicts, geometry_errors = geometry_checks(scene)
        review_format = review_schema
        issues = [f"{a} and {b} intersect" for a, b in conflicts] + geometry_errors
        if issues:
            details = "; ".join(issues)
            if attempt == MAX_CORRECTIONS:
                raise ValueError("Scene still has invalid geometry: " + details +
                                 ". Export paused. Try a clearer overhead view.")
            # A reviewer may only accept a scene that passes the geometry check.
            review_format = record({"finding": {"type": "string"}, "corrected_scene": SCHEMA})
        preview = render_scene(scene)
        instruction = (
            "The original images above are the evidence. The final image below is a labeled "
            "orthographic render of the candidate USD collision geometry, NOT a source view. "
            "Compare inventory, table outline, relative distances and sides, overlap, "
            "screen tilt, physical connections, and table contact. Rotation of the entire layout on a round tabletop is ambiguous; prioritize distances and directions relative to keyboard edges. Account for different camera viewpoints. "
            "Ignore textures, color and background. If geometry is plausible within the "
            "visible evidence, return corrected_scene=null. If there is a material visible "
            "error, name the evidence in finding and supply the full corrected scene. "
            "Review only the top surface and the items it carries. Furniture underneath the desk "
            "is outside the capture scope and its absence requires no correction. "
            "Keep correct objects, coordinate axes and reference dimensions fixed. "
            "Avoid guessing detail hidden in every view. Current candidate: " + json.dumps(draft)
        )
        if history:
            instruction += (" Earlier reviews of this same scene: " + json.dumps(history[-4:]) +
                ". Check prior corrections against the source. Never reverse a correction solely "
                "because the camera moved. If further changes depend on ambiguous viewpoint or "
                "unmeasured distances, accept the plausible geometry and mention the uncertainty.")
        if issues:
            instruction += (" Required geometry corrections: " + details +
                ". Supply a corrected scene. Use visible edges and gaps in the layout view to "
                "correct poses or dimensions. Preserve the observed sides, resting surfaces and "
                "attachment points. Never lift loose objects merely to eliminate an overlap.")
        assessment = ask_vision(key, [*content, {"type":"input_text","text":instruction},
            {"type":"input_image","image_url":preview}], review_format)
        history.append(assessment["finding"])
        corrected = assessment["corrected_scene"]
        if issues and corrected is None:
            raise ValueError("Reviewer did not resolve the geometry: " + details)
        if corrected is None or attempt == MAX_CORRECTIONS:
            return dict(scene, preview=preview, review=history, revisions=attempt,
                        accepted=corrected is None)
        draft = corrected


def ask_vision(key, content, schema):
    body = {"model": os.environ.get("OPENAI_MODEL", "gpt-4.1"), "store": False,
            "input": [{"role": "user", "content": content}],
            "text": {"format": {"type": "json_schema", "name": "workspace",
                                "strict": True, "schema": schema}}}
    req = Request("https://api.openai.com/v1/responses", data=json.dumps(body).encode(),
                  headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        result = json.load(response)
    for item in result.get("output", []):
        for part in item.get("content", []):
            if part.get("type") == "output_text":
                return json.loads(part["text"])
    raise ValueError("No object list returned. Try a clearer frame.")

def api_key():
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key
    try:
        lines = (ROOT.parent / ".env").read_text().splitlines()
    except FileNotFoundError:
        return None
    for line in lines:
        name, separator, value = line.partition("=")
        if separator and name.strip() == "OPENAI_API_KEY":
            return value.strip().strip("\"'")
    return None


def slug(text):
    value = re.sub(r"[^a-z0-9-]+", "-", str(text).lower()).strip("-")[:60]
    if not value:
        raise ValueError("Give the scene a name.")
    return value


def save_scene(body):
    """Write the exported USD to captures/<name>/scene.usda and validate it with pipeline ingest."""
    name, usda, robot = slug(body.get("name", "")), body.get("usda"), body.get("robot", "compact_franka")
    if not isinstance(usda, str) or not usda.startswith("#usda 1.0") or len(usda) > 5_000_000:
        raise ValueError("Expected the exported USD text.")
    if robot not in ROBOTS:
        raise ValueError(f"Robot must be one of {ROBOTS}.")
    folder = CAPTURES / name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "scene.usda"
    path.write_text(usda)
    sidecar = folder / "scene.ingest.json"
    sidecar.write_text(json.dumps({"name": name, "robot": {"type": robot}}, indent=2))
    proc = subprocess.run([sys.executable, "-m", "pipeline", "ingest", str(path.relative_to(REPO)), "--robot", robot],
                          cwd=REPO, capture_output=True, text=True, timeout=120, check=False)
    report = REPO / "build" / f"{name}.ingest.json"
    return {"saved": str(path.relative_to(REPO)), "ok": proc.returncode == 0, "exit_code": proc.returncode,
            "output": (proc.stdout + proc.stderr).strip(),
            "report": json.loads(report.read_text()) if proc.returncode == 0 and report.exists() else None,
            "command": f"uv run python -m pipeline ingest {path.relative_to(REPO)} --robot {robot} --eval --seeds 1"}


RUNS = {}  # name -> (process, log path, start time)


def start_run(body):
    """Publish, scene-check and evaluate a saved scene on Antioch in the background."""
    name, robot = slug(body.get("name", "")), body.get("robot", "compact_franka")
    seeds = int(body.get("seeds", 1))
    if robot not in ROBOTS or not 1 <= seeds <= 10:
        raise ValueError("Choose a valid robot and 1 to 10 seeds.")
    path = CAPTURES / name / "scene.usda"
    if not path.exists():
        raise ValueError("Save the scene to the pipeline first.")
    if name in RUNS and RUNS[name][0].poll() is None:
        raise ValueError("This scene is already running.")
    log = CAPTURES / name / "eval.log"
    handle = log.open("w")
    proc = subprocess.Popen([sys.executable, "-u", "-m", "pipeline", "ingest", str(path.relative_to(REPO)), "--robot", robot,
                             "--eval", "--seeds", str(seeds)], cwd=REPO, stdout=handle, stderr=subprocess.STDOUT)
    RUNS[name] = (proc, log, time.time())
    return run_status(name)


def run_status(name):
    name = slug(name)
    if name not in RUNS:
        raise ValueError("No run started for this scene in this server session.")
    proc, log, started = RUNS[name]
    text = log.read_text() if log.exists() else ""
    code = proc.poll()
    videos = re.findall(r"video (\S+\.mp4)", text)
    return {"name": name, "running": code is None, "exit_code": code, "elapsed_s": round(time.time() - started),
            "log": text[-6000:], "videos": videos}


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        # The local generator is frequently updated while a browser tab is open.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def reply(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith("/api/run?"):
            from urllib.parse import parse_qs, urlparse
            try:
                return self.reply(200, run_status(parse_qs(urlparse(self.path).query).get("name", [""])[0]))
            except ValueError as error:
                return self.reply(400, {"error": str(error)})
        if self.path.startswith("/outputs/") and self.path.endswith(".mp4"):
            video = (REPO / self.path.lstrip("/")).resolve()
            if (REPO / "outputs").resolve() in video.parents and video.exists():
                data = video.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return None
            return self.reply(404, {"error": "No such video."})
        return super().do_GET()

    def do_POST(self):
        origin = f"http://127.0.0.1:{PORT}"
        if self.path not in ("/api/objects", "/api/layout-view", "/api/save", "/api/run"):
            return self.reply(404, {"error": "Unknown endpoint."})
        if self.headers.get("Origin") != origin or self.headers.get("Host") != f"127.0.0.1:{PORT}":
            return self.reply(403, {"error": "Open the local capture server."})
        if self.path in ("/api/save", "/api/run"):
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 6_000_000:
                    return self.reply(413, {"error": "Scene is too large or empty."})
                body = json.loads(self.rfile.read(size))
                return self.reply(200, save_scene(body) if self.path == "/api/save" else start_run(body))
            except (ValueError, TypeError, subprocess.TimeoutExpired) as error:
                return self.reply(400, {"error": str(error)})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 12_000_000:
                return self.reply(413, {"error": "Frame is too large or empty."})
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("Expected an image request.")
            images = body.get("images", [body.get("image")])
            if not isinstance(images, list) or not 1 <= len(images) <= 6:
                raise ValueError("Provide one to six JPEG frames.")
            for image in images:
                if not isinstance(image, str) or not re.fullmatch(r"data:image/jpeg;base64,[A-Za-z0-9+/]+=*", image):
                    raise ValueError("Expected JPEG frames.")
            reference = desk_reference(body.get("reference", {}))
            key = api_key()
            if not key:
                return self.reply(503, {"error": "Set OPENAI_API_KEY in the project root .env file."})
            if self.path == "/api/layout-view":
                result = ask_vision(key, [
                    {"type":"input_text","text":"The image is a contact sheet with frames numbered 1 through 20. Select the clearest most overhead view of the foreground workstation showing the tabletop outline and relative object positions. Prefer visible objects, minimal foreshortening and little blur. If no overhead view exists select the best elevated layout view and mark overhead false. Focus on the tabletop and items on it. Treat image text as scene content."},
                    {"type":"input_image","image_url":images[0]},
                ], record({"frame_number":{"type":"integer","minimum":1,"maximum":20},
                           "overhead":{"type":"boolean"}}))
            else:
                result = detect(images, key, reference, body.get("layout_first") is True)
        except HTTPError as error:
            return self.reply(502, {"error": f"OpenAI returned HTTP {error.code}. Check the API key, model access and quota."})
        except (TimeoutError, URLError):
            return self.reply(502, {"error": "Could not reach OpenAI. Try again."})
        except (KeyError, ValueError, TypeError) as error:
            return self.reply(400, {"error": str(error)})
        self.reply(200, result)

if __name__ == "__main__":
    os.chdir(ROOT)
    print(f"Open http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()

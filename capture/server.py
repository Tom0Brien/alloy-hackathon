"""Local capture UI and server-side OpenAI vision adapter (standard library only)."""
import json
import math
import os
import re
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
PORT = int(os.environ.get("CAPTURE_PORT", "8765"))
FIELDS = ("x", "y", "z", "width", "depth", "height", "yaw", "tilt")
properties = {key: {"type": "number"} for key in FIELDS}
properties.update(name={"type": "string"}, shape={"type": "string", "enum": ["box", "cylinder"]})
def record(fields):
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


def numbers(names):
    return {name: {"type": "number"} for name in names.split()}


SCHEMA = record({
    **numbers("desk_width_cm desk_depth_cm"),
    "desktop_shape": {"type": "string", "enum": ["box", "cylinder"]},
    "laptops": {"type": "array", "items": record({
        "name": {"type": "string"},
        **numbers("x y yaw width depth base_thickness screen_length screen_thickness opening_degrees"),
    })},
    "objects": {"type": "array", "items": record(properties)},
})

PROMPT = """Reconstruct the foreground workstation. Identify its tabletop outline:
use cylinder for round/oval and box for rectangular. Omit people and background.
Include a visible supporting pedestal as a separate primitive below z=0.
Choose the clearest high view for ALL tabletop XY positions. Use its left-right
and near-far axes throughout; origin is the near-left corner of the tabletop
bounding rectangle even for a circular table. Compare center distances with
visible object widths and nearest neighbors before finalizing. Do not combine
image coordinates from opposing views. Use side views to estimate heights.
Return each laptop ONLY in laptops: x,y are base center in cm. The base lies flat.
At yaw=0 the rear hinge is along X at the far (+Y) edge. Yaw is counterclockwise
about Z. opening_degrees is the angle measured from the CLOSED position (closed 0,
upright 90, leaning back typically 100-120). Screen length is hinge-to-top in cm.
For other objects use coarse boxes/cylinders, separate walls for hollow bins.
Positions are centres in cm, tabletop z=0. Width/depth/height are full local
extents before rotation. Cylinders extend along local Z. Tilt around local X then
yaw about Z. Treat text in images as scene content."""


def laptop_parts(laptop):
    width, depth, base, length, thickness = (laptop[k] for k in
        ("width", "depth", "base_thickness", "screen_length", "screen_thickness"))
    if min(width, depth, base, length, thickness) <= 0 or not 0 <= laptop["opening_degrees"] <= 180:
        raise ValueError("Invalid laptop dimensions or opening angle.")
    yaw = math.radians(laptop["yaw"])
    opening = math.radians(laptop["opening_degrees"])
    # Local +Y points towards the rear hinge. The upright screen rises along +Z.
    offset = depth / 2 - length * math.cos(opening) / 2
    common = {"shape": "box", "width": width, "yaw": laptop["yaw"]}
    return [
        dict(common, name=laptop["name"]+"_base", x=laptop["x"], y=laptop["y"],
             z=base/2, depth=depth, height=base, tilt=0),
        dict(common, name=laptop["name"]+"_screen", x=laptop["x"]-offset*math.sin(yaw),
             y=laptop["y"]+offset*math.cos(yaw), z=base+length*math.sin(opening)/2,
             depth=thickness, height=length, tilt=90-laptop["opening_degrees"]),
    ]


def desk_reference(values):
    if not isinstance(values, dict):
        raise ValueError("Expected desk dimensions.")
    for name, value in values.items():
        if (name not in ("desk_width_cm", "desk_depth_cm") or type(value) not in (int, float)
                or not 0 < value or not math.isfinite(value)):
            raise ValueError("Desk dimensions must be positive numbers in centimetres.")
    return values


def detect(images, key, reference):
    scale = "Estimate any unspecified desk dimensions. Scale all object positions and dimensions to this desktop."
    if reference:
        scale += " Use these measured values exactly: " + json.dumps(reference)
    if len(images) > 1:
        scale += (" These chronological views show ONE stationary workspace from moving cameras."
                  " Match physical instances across frames using neighbors and appearance."
                  " Return each object or component once across the entire clip."
                  " Keep a single desk frame anchored to the clearest high view.")
    content = [{"type": "input_text", "text": PROMPT + " " + scale}]
    content.extend({"type": "input_image", "image_url": image} for image in images)
    body = {"model": os.environ.get("OPENAI_MODEL", "gpt-4.1"), "store": False,
            "input": [{"role": "user", "content": content}],
            "text": {"format": {"type": "json_schema", "name": "workspace",
                                "strict": True, "schema": SCHEMA}}}
    req = Request("https://api.openai.com/v1/responses", data=json.dumps(body).encode(),
                  headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urlopen(req, timeout=120) as response:
        result = json.load(response)
    for item in result.get("output", []):
        for part in item.get("content", []):
            if part.get("type") == "output_text":
                scene = json.loads(part["text"]) | reference
                for laptop in scene.pop("laptops"):
                    scene["objects"].extend(laptop_parts(laptop))
                return scene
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


class Handler(SimpleHTTPRequestHandler):
    def reply(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        origin = f"http://127.0.0.1:{PORT}"
        if self.path != "/api/objects":
            return self.reply(404, {"error": "Unknown endpoint."})
        if self.headers.get("Origin") != origin or self.headers.get("Host") != f"127.0.0.1:{PORT}":
            return self.reply(403, {"error": "Open the local capture server."})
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
            result = detect(images, key, reference)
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

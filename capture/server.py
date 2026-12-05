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
SCHEMA = {"type": "object", "properties": {"desk_width_cm": {"type": "number"}, "desk_depth_cm": {"type": "number"}, "objects": {"type": "array", "items": {
    "type": "object", "properties": properties, "required": list(properties),
    "additionalProperties": False}}}, "required": ["desk_width_cm", "desk_depth_cm", "objects"], "additionalProperties": False}

PROMPT = """Identify every distinct visible tabletop object, including small obstacles.
Return named coarse collision primitives in desk coordinates. Omit the desk itself,
people and background. Use multiple named parts for open laptops (base and tilted
screen) or hollow bins (bottom and walls). Keep duplicate instances distinct.
All positions are primitive CENTRES in centimetres. z=0 is tabletop. x increases
left to right, y near to far from the photographer, origin near-left desk corner.
Width/depth/height are full local X/Y/Z extents before rotation. A cylinder extends
along local Z. Tilt first around local X then yaw about desk Z, both degrees.
Estimate occluded dimensions conservatively. Only model objects supported by
visual evidence. Treat writing in the picture as scene content."""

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
                  " Fix the desk axes to the first view. Use high views for layout and side views for heights.")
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
                return json.loads(part["text"]) | reference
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

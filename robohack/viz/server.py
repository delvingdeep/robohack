"""Read-only live viewer for the YAM station: cameras, depth, joint state, safety.

Needs the Jetson's sensor ports forwarded (see README). Never sends commands to the robot:
the only operator-console route it touches is GET /api/status.

    uv run python -m robohack.viz.server   # then open http://localhost:8765
"""

from __future__ import annotations

import argparse
import io
import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from robohack.kin.fk import StationFK

RELAY = "http://127.0.0.1:18089"        # RealSense relay
RELAY_ARDUCAM = "http://127.0.0.1:18090"
CONSOLE = "http://127.0.0.1:18096"
CAMERAS = {  # id -> (label, relay base)
    "16": ("Top (D435, depth)", RELAY),
    "10": ("Left wrist (D405)", RELAY),
    "4": ("Right wrist (D405)", RELAY),
    "18": ("Arducam", RELAY_ARDUCAM),
}
INDEX = Path(__file__).with_name("index.html")
FK = StationFK()
FK_LOCK = threading.Lock()  # MjData is shared between request threads

# Turbo-like colormap anchors (near -> far).
_ANCHORS = np.array([
    [48, 18, 59], [70, 107, 227], [41, 187, 236], [49, 242, 153],
    [163, 253, 61], [237, 208, 58], [251, 128, 34], [208, 47, 5], [122, 4, 3],
], dtype=np.float32)


def colorize_depth(depth_m: np.ndarray, near: float, far: float) -> np.ndarray:
    t = np.clip((depth_m - near) / max(far - near, 1e-6), 0, 1) * (len(_ANCHORS) - 1)
    lo = np.floor(t).astype(int)
    hi = np.minimum(lo + 1, len(_ANCHORS) - 1)
    f = (t - lo)[..., None]
    rgb = _ANCHORS[lo] * (1 - f) + _ANCHORS[hi] * f
    rgb[depth_m <= 0] = 0  # no reading
    return rgb.astype(np.uint8)


def fetch(url: str, timeout: float = 3.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        path, _, query = self.path.partition("?")
        params = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
        try:
            if path == "/":
                return self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
            if path == "/api/config":
                return self._json(200, {k: v[0] for k, v in CAMERAS.items()})
            if path == "/api/status":
                status = json.loads(fetch(f"{CONSOLE}/api/status"))
                try:
                    with FK_LOCK:
                        status["ee"] = FK.ee_poses(status["joints"])
                except (KeyError, ValueError) as e:
                    status["ee_error"] = str(e)
                return self._json(200, status)
            if path == "/api/workspace":
                return self._json(200, {"boxes": {a: b.tolist() for a, b in FK.workspace_boxes.items()},
                                        "table_z_m": FK.safety["table_z_m"]})
            if path == "/api/cameras":
                # Query each relay on its own so one relay being down doesn't hide the others.
                merged = {}
                for base in (RELAY, RELAY_ARDUCAM):
                    try:
                        try:
                            # The relay's status page takes ~4 s to build (timing stats for every camera).
                            merged.update(json.loads(fetch(f"{base}/", timeout=10))["cameras"])
                        except urllib.error.HTTPError as e:  # relay returns 503 when a camera is stale
                            merged.update(json.loads(e.read())["cameras"])
                    except (urllib.error.URLError, OSError, KeyError, ValueError) as e:
                        for cam, (_, cam_base) in CAMERAS.items():
                            if cam_base == base:
                                merged[cam] = {"fresh": False, "frame_age_s": None,
                                               "error": f"relay unreachable: {type(e).__name__}"}
                return self._json(200, merged)
            if path.startswith("/cam/"):
                return self._stream(path.split("/")[2])
            if path.startswith("/depth/"):
                cam = path.split("/")[2].removesuffix(".png")
                if cam not in CAMERAS:
                    return self._json(404, {"error": f"unknown camera {cam}"})
                near, far = float(params.get("near", 0.15)), float(params.get("far", 1.5))
                d = np.load(io.BytesIO(fetch(f"{CAMERAS[cam][1]}/{cam}/rgbd-raw.npz", 5)))
                buf = io.BytesIO()
                Image.fromarray(colorize_depth(d["depth_m"], near, far)).save(buf, "PNG")
                return self._send(200, buf.getvalue(), "image/png")
            self._json(404, {"error": "not found"})
        except (urllib.error.URLError, OSError, KeyError, ValueError) as e:
            try:
                self._json(502, {"error": f"{type(e).__name__}: {e}"})
            except OSError:
                pass

    def _stream(self, cam: str):
        if cam not in CAMERAS:
            return self._json(404, {"error": f"unknown camera {cam}"})
        upstream = urllib.request.urlopen(f"{CAMERAS[cam][1]}/{cam}", timeout=5)
        self.send_response(200)
        self.send_header("Content-Type", upstream.headers["Content-Type"])
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            while chunk := upstream.read1(64 * 1024):
                self.wfile.write(chunk)
        except OSError:
            pass  # browser closed the tab
        finally:
            upstream.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    srv.daemon_threads = True
    print(f"viewer on http://localhost:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()

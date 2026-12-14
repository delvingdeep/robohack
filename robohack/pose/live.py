"""Real-time, view-agnostic object poses from the station's cameras.

Pulls the latest RGB-D frame from each camera on the Jetson's relay (GET only), puts them
all in one arm's base frame, and prints one JSON line per fused frame set. The wrist
cameras and arm masking use the live joints from the teleop bridge's /status (GET only).
Never sends anything to the robot.

    # all three cameras, fused, poses in the left arm's base frame
    uv run --extra pose python -m robohack.pose.live --cameras top,left,right --arm left

    # through the cloud models (SAM / detector masks), same output
    uv run --extra pose python -m robohack.pose.live --cloud http://<gpu-host>:8700 --prompts "cube,apple"

    # synthetic scene with depth on all three cameras (3D view, poses) while the relay has none
    uv run --extra pose python -m robohack.pose.live --replay --cameras top,left,right --cloud http://127.0.0.1:8700

    # offline on saved captures (one fused set: top.npz left.npz right.npz)
    uv run --extra pose python -m robohack.pose.live --npz top=top.npz --overlay out.png
"""

from __future__ import annotations

import argparse
import http.client
import io
import json
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from robohack.pose.calib import StationCalib
from robohack.pose.camera import RELAY, RELAY_CAMERAS, RGBD

JOINTS_CONFIG = Path(__file__).resolve().parent.parent / "assets" / "station" / "live_joints.json"
MAX_SKEW_S = 0.10  # drop fused sets whose frames were captured further apart than this


def to_calibration_order(joints: list[float], order: str) -> list[float]:
    """Reorder 12 joints reported as `order` ('left,right' or 'right,left') to left-then-right
    in the camera calibration's arm naming."""
    if order.replace(" ", "") == "right,left":
        return list(joints[6:]) + list(joints[:6])
    if order.replace(" ", "") != "left,right":
        raise ValueError(f"unknown joint order {order!r}")
    return list(joints)


_last_joints: tuple[float, list[float], str] | None = None


def current_joints(config: Path = JOINTS_CONFIG, timeout: float = 3.0,
                   reuse_s: float = 5.0) -> tuple[list[float] | None, str | None]:
    """Live joints (left 6, right 6, calibration naming) from the first source that answers.
    If none answers in time, the last good reading is reused for up to reuse_s seconds
    (the bridge's status is large and the Jetson can be slow to send it)."""
    global _last_joints
    for name, src in json.loads(config.read_text())["sources"].items():
        try:
            with urllib.request.urlopen(src["url"], timeout=timeout) as r:
                j = json.loads(r.read()).get(src["key"])
            if isinstance(j, list) and len(j) == 12:
                q = to_calibration_order([float(x) for x in j], src["order"])
                _last_joints = (time.monotonic(), q, name)
                return q, name
        except (OSError, ValueError):
            continue
    if _last_joints and time.monotonic() - _last_joints[0] < reuse_s:
        return _last_joints[1], f"{_last_joints[2]} (reused, {time.monotonic() - _last_joints[0]:.1f}s old)"
    return None, None


def grab(camera: str, relay: str) -> bytes:
    """The camera's latest RGB-D frame (relay npz); if the relay serves no depth for it
    (RGB-only mode), its latest colour snapshot as JPEG bytes instead."""
    base = f"{relay}/{RELAY_CAMERAS.get(camera, camera)}"
    try:
        with urllib.request.urlopen(f"{base}/rgbd-raw.npz", timeout=3.0) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
    with urllib.request.urlopen(f"{base}/snapshot.jpg", timeout=3.0) as r:
        return r.read()


def pack(bodies: dict[str, bytes], request: dict, compact: bool = True) -> bytes:
    """Request for the cloud server: a zip of camera frames plus request.json. With compact,
    RGB-D frames go as JPEG + 16-bit depth PNG (robohack.pose.wire, ~10x smaller)."""
    from robohack.pose.camera import RGBD
    from robohack.pose.wire import encode
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for cam, b in bodies.items():
            if isinstance(b, RGBD):  # replay frames are already decoded
                for name, data in encode(b).items():
                    z.writestr(name, data)
            elif b[:2] == b"\xff\xd8":  # colour-only snapshot (JPEG)
                z.writestr(f"{cam}.jpg", b)
                z.writestr(f"{cam}.meta.json", json.dumps({"camera": cam, "captured_at": time.time()}))
            elif compact:
                for name, data in encode(RGBD.from_npz(b, camera=cam)).items():
                    z.writestr(name, data)
            else:
                z.writestr(f"{cam}.npz", b)
        z.writestr("request.json", json.dumps(request))
    return buf.getvalue()


_local = threading.local()


def _post(url: str, path: str, data: bytes, timeout: float = 120.0) -> bytes:
    """POST on a kept-alive connection (one per thread): saves a round trip per frame set."""
    u = urllib.parse.urlsplit(url)
    key = (u.scheme, u.netloc)
    conn = getattr(_local, "conns", {}).get(key)
    for attempt in (0, 1):
        if conn is None:
            cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
            conn = cls(u.netloc, timeout=timeout)
            _local.__dict__.setdefault("conns", {})[key] = conn
        try:
            conn.request("POST", u.path.rstrip("/") + path, body=data,
                         headers={"Content-Type": "application/zip", "Connection": "keep-alive"})
            r = conn.getresponse()
            body = r.read()
            if r.status >= 400:
                raise RuntimeError(f"HTTP {r.status}: {body[:300].decode(errors='replace')}")
            return body
        except (http.client.HTTPException, OSError):
            conn.close()
            _local.conns.pop(key, None)
            conn = None
            if attempt:
                raise
    raise RuntimeError("unreachable")


def via_cloud(url: str, bodies: dict, request: dict, compact: bool = True) -> dict:
    data = pack(bodies, request, compact)
    out = json.loads(_post(url, "/perceive_views", data))  # the first call may load a model
    out["upload_kb"] = round(len(data) / 1024)
    return out


def run_local(bodies: dict[str, bytes], request: dict, calib: StationCalib, overlay: Path | None = None) -> dict:
    from robohack.pose.fuse import perceive_request
    rgb_only = sorted(c for c, b in bodies.items() if b[:2] == b"\xff\xd8")
    out, frames, scene = perceive_request({c: b for c, b in bodies.items() if c not in rgb_only}, request, calib)
    out.setdefault("skipped", {}).update({c: "no depth (relay in RGB-only mode)" for c in rgb_only})
    if overlay is not None and scene is not None:
        from robohack.pose.overlay import render
        render(frames[0], scene, out.get("free_spot"), view=0).save(overlay)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cameras", default="top", help="comma list of top,left,right")
    ap.add_argument("--arm", default="left", choices=["left", "right"], help="output base frame")
    ap.add_argument("--relay", default=RELAY)
    ap.add_argument("--cloud", help="perception server URL; omit to run locally (depth only)")
    ap.add_argument("--prompts", help="comma-separated object names (cloud; default: the demo page's)")
    ap.add_argument("--model", help="cloud model, e.g. sam3, gdino-sam2, depth (default: the demo page's)")
    ap.add_argument("--raw", action="store_true", help="send the relay's raw npz instead of compact frames")
    ap.add_argument("--hz", type=float, default=5.0)
    ap.add_argument("--count", type=int, default=0, help="stop after N sets (0 = until Ctrl-C)")
    ap.add_argument("--npz", nargs="*", help="saved captures camera=path instead of the live relay")
    ap.add_argument("--no-mask-arms", action="store_true", help="do not cut the arms out using live joints")
    ap.add_argument("--footprint", type=float, default=0.06, help="free-spot size to look for (m)")
    ap.add_argument("--overlay", type=Path, help="write a debug picture of the first camera (local mode)")
    ap.add_argument("--replay", action="store_true",
                    help="synthetic station scene with depth for all cameras (robohack.pose.replay)")
    ap.add_argument("--inflight", type=int, default=2,
                    help="frame sets in flight at once (cloud); 2-3 hides the network round trip")
    a = ap.parse_args(argv)

    cams = [c.strip() for c in a.cameras.split(",") if c.strip()]
    calib = StationCalib()
    grabber = ThreadPoolExecutor(max_workers=max(1, len(cams)))

    def one_set() -> dict:
        t = time.monotonic()
        try:
            truth = None
            if a.replay:
                from robohack.pose import replay
                bodies, joints, truth = replay.frames(tuple(cams), calib=calib)
                src = "replay"
            else:
                if a.npz:
                    bodies = {k: Path(v).read_bytes() for k, v in (s.split("=", 1) for s in a.npz)}
                else:
                    bodies = dict(zip(cams, grabber.map(lambda c: grab(c, a.relay), cams)))
                joints, src = current_joints() if (set(bodies) - {"top"} or not a.no_mask_arms) else (None, None)
            request = {"arm": a.arm, "joints": joints, "joints_source": src,
                       "mask_arms": not (a.no_mask_arms or a.replay),  # replay draws no arms
                       "footprint_m": a.footprint, "max_skew_s": MAX_SKEW_S}
            request["source"] = "replay" if a.replay else "live"
            if truth is not None:
                request["truth"] = truth
            if a.prompts is not None:
                request["prompts"] = [p for p in a.prompts.split(",") if p.strip()]
            if a.model:
                request["model"] = a.model
            if a.cloud:
                out = via_cloud(a.cloud, bodies, request, not a.raw)
            else:
                if a.replay:
                    bodies = {c: f.to_npz() for c, f in bodies.items()}
                out = run_local(bodies, request, calib, a.overlay)
        except Exception as e:  # keep streaming; report the failure for this set
            out = {"error": f"{type(e).__name__}: {e}"}
        out["latency_ms"] = round((time.monotonic() - t) * 1e3, 1)
        return out

    once = bool(a.npz)
    inflight = max(1, a.inflight if a.cloud and not once else 1)
    senders = ThreadPoolExecutor(max_workers=inflight)
    pending, n, sent, next_t = set(), 0, 0, time.monotonic()
    while a.count == 0 or n < a.count:
        while len(pending) < inflight and (a.count == 0 or sent < a.count) and time.monotonic() >= next_t \
                and not (once and sent):
            pending.add(senders.submit(one_set))
            sent += 1
            next_t = time.monotonic() + 1.0 / a.hz
        done = [f for f in pending if f.done()]
        for f in done:
            pending.discard(f)
            print(json.dumps(f.result()), flush=True)
            n += 1
        if once and n:
            break
        time.sleep(0.005)
    return 0


if __name__ == "__main__":
    sys.exit(main())

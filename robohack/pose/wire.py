"""Compact frame format for sending camera frames to the perception server.

The relay's rgbd-raw.npz is ~1.6 MB per camera. Here a frame is three small files:

    <cam>.jpg         colour, JPEG (quality 90)
    <cam>.depth.png   depth in millimetres, 16-bit PNG (lossless at 1 mm; 0 = no depth)
    <cam>.meta.json   the relay metadata (intrinsics, capture time, ...)

about 10x smaller in total. A frame without depth (the relay in RGB-only mode) is just
<cam>.jpg (+ meta): the server then returns 2D model results only.
"""

from __future__ import annotations

import io
import json

import numpy as np
from PIL import Image

from robohack.pose.camera import RGBD, Intrinsics


def encode(frame: RGBD, quality: int = 90) -> dict[str, bytes]:
    cam = frame.camera
    out: dict[str, bytes] = {}
    buf = io.BytesIO()
    Image.fromarray(frame.rgb).save(buf, "JPEG", quality=quality)
    out[f"{cam}.jpg"] = buf.getvalue()
    if frame.depth_m is not None:
        mm = np.nan_to_num(frame.depth_m * 1000.0, nan=0.0, posinf=0.0, neginf=0.0)
        buf = io.BytesIO()
        Image.fromarray(np.clip(np.round(mm), 0, 65535).astype(np.uint16)).save(buf, "PNG", compress_level=1)
        out[f"{cam}.depth.png"] = buf.getvalue()
    meta = dict(frame.meta, camera=cam, captured_at=frame.captured_at)
    if frame.K is not None:
        meta["factory_color_intrinsics"] = {**frame.K.as_dict(), "ppx": frame.K.cx, "ppy": frame.K.cy,
                                            "model": meta.get("factory_color_intrinsics", {}).get("model", "brown_conrady")}
    out[f"{cam}.meta.json"] = json.dumps(meta).encode()
    return out


def decode(files: dict[str, bytes]) -> dict[str, RGBD]:
    """Frames by camera from a set of wire files (and/or relay .npz files)."""
    frames: dict[str, RGBD] = {}
    for name, body in files.items():
        if name.endswith(".npz"):
            cam = name.removesuffix(".npz")
            frames[cam] = RGBD.from_npz(body, camera=cam)
    for name in files:
        if not name.endswith(".jpg"):
            continue
        cam = name.removesuffix(".jpg")
        rgb = np.asarray(Image.open(io.BytesIO(files[name])).convert("RGB"))
        meta = json.loads(files[f"{cam}.meta.json"]) if f"{cam}.meta.json" in files else {}
        depth = None
        if f"{cam}.depth.png" in files:
            mm = np.asarray(Image.open(io.BytesIO(files[f"{cam}.depth.png"]))).astype(np.float32)
            if mm.shape != rgb.shape[:2]:
                raise ValueError(f"{cam}: depth {mm.shape} does not match colour {rgb.shape[:2]}")
            depth = np.where(mm > 0, mm / 1000.0, np.nan).astype(np.float32)
        K = Intrinsics.from_metadata(meta) if "factory_color_intrinsics" in meta else None
        frames[cam] = RGBD(rgb, depth, K, cam, float(meta.get("captured_at", 0.0)), meta)
    return frames

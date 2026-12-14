"""RGB-D frames from the station's camera relay (read-only) or from saved .npz captures.

The relay serves `/<cam>/rgbd-raw.npz` with `rgb` (H,W,3 uint8), `depth_m` (H,W float32,
aligned to color, optical z in meters) and a JSON `metadata` string that carries the
factory color intrinsics. Saved station captures use the same format.
"""

from __future__ import annotations

import io
import json
import urllib.request
from dataclasses import astuple, dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

RELAY = "http://127.0.0.1:18089"  # Jetson port 8089, forwarded (see README)
RELAY_CAMERAS = {"top": "16", "left": "10", "right": "4"}


@dataclass
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    coeffs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)  # k1 k2 p1 p2 k3 (RealSense order)

    @classmethod
    def from_metadata(cls, meta: dict) -> "Intrinsics":
        k = meta["factory_color_intrinsics"]
        coeffs = tuple(float(c) for c in k.get("coeffs", [0] * 5))
        model = k.get("model", "")
        if any(abs(c) > 1e-9 for c in coeffs) and "brown_conrady" not in model:
            raise ValueError(f"distortion model {model} is not handled")
        return cls(k["fx"], k["fy"], k["ppx"], k["ppy"], k["width"], k["height"], coeffs)

    def as_dict(self) -> dict:
        return dict(fx=self.fx, fy=self.fy, cx=self.cx, cy=self.cy, width=self.width, height=self.height,
                    coeffs=list(self.coeffs))

    def normalized_rays(self) -> tuple[np.ndarray, np.ndarray]:
        """(x, y) per pixel with z=1, distortion removed (as rs2_deproject_pixel_to_point does)."""
        return _rays(astuple(self))


@lru_cache(maxsize=8)
def _rays(k: tuple) -> tuple[np.ndarray, np.ndarray]:
    fx, fy, cx, cy, width, height, (k1, k2, p1, p2, k3) = k
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    xo, yo = (u - cx) / fx, (v - cy) / fy
    x, y = xo.copy(), yo.copy()
    if any(abs(c) > 1e-9 for c in (k1, k2, p1, p2, k3)):
        for _ in range(10):  # invert Brown-Conrady by fixed-point iteration
            r2 = x * x + y * y
            icdist = 1.0 / (1 + ((k3 * r2 + k2) * r2 + k1) * r2)
            xq, yq = x / icdist, y / icdist
            dx = 2 * p1 * xq * yq + p2 * (r2 + 2 * xq * xq)
            dy = 2 * p2 * xq * yq + p1 * (r2 + 2 * yq * yq)
            x, y = (xo - dx) * icdist, (yo - dy) * icdist
    return x.astype(np.float32), y.astype(np.float32)


@dataclass
class RGBD:
    rgb: np.ndarray
    depth_m: np.ndarray
    K: Intrinsics
    camera: str
    captured_at: float
    meta: dict = field(repr=False, default_factory=dict)

    @classmethod
    def from_npz(cls, src: str | Path | bytes, camera: str | None = None) -> "RGBD":
        f = io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src
        with np.load(f, allow_pickle=False) as d:
            meta = json.loads(str(d["metadata"]))
            rgb, depth = d["rgb"], d["depth_m"].astype(np.float32)
        K = Intrinsics.from_metadata(meta)
        if depth.shape != (K.height, K.width) or rgb.shape[:2] != depth.shape:
            raise ValueError(f"shape mismatch rgb {rgb.shape} depth {depth.shape} K {K.width}x{K.height}")
        if meta.get("depth_aligned_to") not in (None, "color"):
            raise ValueError(f"depth aligned to {meta['depth_aligned_to']}, expected color")
        return cls(rgb, depth, K, camera or meta.get("camera", "?"), float(meta.get("captured_at", 0.0)), meta)

    def to_npz(self) -> bytes:
        """Same format as the relay's rgbd-raw.npz."""
        meta = dict(self.meta)
        meta.setdefault("camera", self.camera)
        meta.setdefault("captured_at", self.captured_at)
        meta.setdefault("depth_aligned_to", "color")
        meta["factory_color_intrinsics"] = {
            "width": self.K.width, "height": self.K.height, "fx": self.K.fx, "fy": self.K.fy,
            "ppx": self.K.cx, "ppy": self.K.cy, "model": "distortion.inverse_brown_conrady",
            "coeffs": list(self.K.coeffs)}
        buf = io.BytesIO()
        np.savez(buf, rgb=self.rgb, depth_m=self.depth_m, metadata=np.array(json.dumps(meta)))
        return buf.getvalue()

    def points_camera(self) -> np.ndarray:
        """(H, W, 3) points in the color optical frame (x right, y down, z forward); NaN where no depth."""
        x, y = self.K.normalized_rays()
        z = np.where(self.depth_m > 0, self.depth_m, np.nan)
        return np.stack([x * z, y * z, z], axis=-1)


def fetch(camera: str = "top", relay: str = RELAY, timeout: float = 3.0) -> RGBD:
    """One aligned RGB-D frame from the relay. GET only; never commands the robot."""
    cam = RELAY_CAMERAS.get(camera, camera)
    with urllib.request.urlopen(f"{relay}/{cam}/rgbd-raw.npz", timeout=timeout) as r:
        return RGBD.from_npz(r.read(), camera=camera)

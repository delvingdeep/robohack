"""Replay mode: a synthetic station scene with real depth for all three cameras.

Use it to see the whole pipeline (3D view, poses, model switching) while the relay sends
no depth. Coloured, shaded boxes stand on the table; the top camera uses the real
overhead calibration and intrinsics, the wrist cameras sit where FK puts them for two of
the calibration's own arm poses (D405-like intrinsics with lens distortion). Objects move
slowly so a stream shows change, and the true poses are sent along for comparison.

    uv run --extra pose python -m robohack.pose.live --replay --cloud http://127.0.0.1:8700
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from robohack.pose.calib import StationCalib
from robohack.pose.camera import RGBD, Intrinsics

TABLE_Z = -0.16  # table height in the left base frame
TOP_K = Intrinsics(455.4813, 455.5192, 320.1718, 187.0437, 640, 360)
WRIST_K = Intrinsics(326.36, 325.99, 320.0, 180.0, 640, 360, (-0.0513, 0.0625, -0.0007, 0.00005, -0.0217))

# Two arm poses from the station's calibration (native-both-overhead-20261015, checks L5 and
# R1), in calibration order (left 6, right 6): both wrist cameras look down at the table.
REPLAY_JOINTS = [
    0.2478, 0.9413, 1.0454, -1.2209, 0.8139, 1.3876,
    -0.049, 0.9615, 0.9863, -0.8043, -0.4812, -0.8185,
]


@dataclass
class Item:
    label: str
    rgb: tuple[int, int, int]
    xy: tuple[float, float]   # centre in the left base frame (m)
    yaw_deg: float
    size: tuple[float, float, float]  # L, W, H (m)
    orbit_m: float = 0.0       # moves on a small circle when > 0
    spin_dps: float = 0.0      # turns at this many deg/s


SCENE = [
    Item("red cube", (200, 35, 40), (0.45, -0.20), 20, (0.05, 0.05, 0.05), spin_dps=15),
    Item("green cube", (40, 150, 70), (0.55, -0.38), -10, (0.05, 0.05, 0.05)),
    Item("orange block", (240, 130, 30), (0.38, -0.35), 35, (0.10, 0.05, 0.04), orbit_m=0.04),
    Item("purple cube", (110, 50, 150), (0.60, -0.15), 0, (0.03, 0.03, 0.03)),
    Item("blue box", (40, 90, 190), (0.32, -0.08), -25, (0.12, 0.08, 0.06)),
    Item("yellow block", (230, 200, 40), (0.50, -0.50), 70, (0.08, 0.03, 0.025)),
]


def poses_at(t: float) -> list[tuple[Item, tuple[float, float], float]]:
    out = []
    for it in SCENE:
        x, y = it.xy
        if it.orbit_m:
            a = 2 * np.pi * t / 20.0
            x, y = x + it.orbit_m * np.cos(a), y + it.orbit_m * np.sin(a)
        out.append((it, (x, y), it.yaw_deg + it.spin_dps * t))
    return out


def render(T_base_cam: np.ndarray, K: Intrinsics, camera: str, t: float, noise_m: float = 0.001,
           seed: int = 0) -> RGBD:
    """Ray-cast the table and items: colour with simple shading, depth with sensor noise."""
    x, y = K.normalized_rays()
    d_cam = np.stack([x, y, np.ones_like(x)], -1).astype(np.float64)
    R, o = T_base_cam[:3, :3], T_base_cam[:3, 3]
    d = d_cam @ R.T  # base-frame ray directions; ray parameter == optical depth
    light = np.array([0.3, 0.2, 1.0]) / np.linalg.norm([0.3, 0.2, 1.0])

    with np.errstate(divide="ignore", invalid="ignore"):
        tt = (TABLE_Z - o[2]) / d[..., 2]
    tt[(tt <= 0) | ~np.isfinite(tt)] = np.inf
    px = o + tt[..., None] * np.where(np.isfinite(tt)[..., None], d, 0)
    shade = 0.92 + 0.05 * np.clip(px[..., 0], 0, 1)  # brighter away from the robot
    rgb = np.where(np.isfinite(tt)[..., None], np.stack([214 * shade, 214 * shade, 208 * shade], -1), 30)

    for it, (cx, cy), yaw in poses_at(t):
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        Rb = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        ob = (o - np.array([cx, cy, TABLE_Z + it.size[2] / 2])) @ Rb
        db = d @ Rb
        half = np.array(it.size) / 2
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (-half - ob) / db, (half - ob) / db
        tmin = np.minimum(t1, t2)
        tn, tf = tmin.max(-1), np.maximum(t1, t2).min(-1)
        hit = (tn <= tf) & (tn > 0) & (tn < tt)
        if not hit.any():
            continue
        axis = tmin.argmax(-1)  # the face the ray entered through
        n_local = np.zeros(d.shape)
        np.put_along_axis(n_local, axis[..., None], -np.sign(np.take_along_axis(db, axis[..., None], -1)), -1)
        n = n_local @ Rb.T
        lam = 0.45 + 0.55 * np.clip(n @ light, 0, 1)
        tt = np.where(hit, tn, tt)
        rgb = np.where(hit[..., None], np.array(it.rgb)[None, None, :] * lam[..., None], rgb)

    depth = np.where(np.isfinite(tt), tt, 0).astype(np.float32)
    rng = np.random.default_rng(seed)
    depth += rng.normal(0, noise_m, depth.shape).astype(np.float32) * (depth > 0)
    rgb = np.clip(rgb + rng.normal(0, 2.5, rgb.shape), 0, 255).astype(np.uint8)
    meta = {"camera": camera, "source": "replay (synthetic)", "depth_aligned_to": "color"}
    return RGBD(rgb, depth, K, camera, time.time(), meta)


def frames(cameras=("top", "left", "right"), t: float | None = None,
           calib: StationCalib | None = None) -> tuple[dict[str, RGBD], list[float], list[dict]]:
    """One synthetic frame set: frames by camera, the joints that place the wrist cameras,
    and the true object poses (left base frame) for comparison."""
    calib = calib or StationCalib()
    t = time.time() % 3600 if t is None else t
    out = {}
    for i, cam in enumerate(cameras):
        T = calib.base_T_camera(cam, "left", REPLAY_JOINTS)
        out[cam] = render(T, TOP_K if cam == "top" else WRIST_K, cam, t, seed=int(t * 10) + i)
    stamp = time.time()
    for f in out.values():
        f.captured_at = stamp
        f.meta["captured_at"] = stamp
    truth = [{"label": it.label, "pos_m": [round(x, 4), round(y, 4), round(TABLE_Z + it.size[2] / 2, 4)],
              "yaw_deg": round(yaw % 180, 1), "size_m": list(it.size)} for it, (x, y), yaw in poses_at(t)]
    return out, list(REPLAY_JOINTS), truth

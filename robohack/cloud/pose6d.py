"""Full 6D poses from the FoundationPose service, on top of the depth + mask scene.

The depth step gives each object an upright box (position, yaw, size). For objects whose
shape is known, either a box (labels like cube/block/box) or a mesh file in
assets/meshes/<label>.{ply,obj,stl}, FoundationPose fits that shape to the image and depth
and returns the full rotation (tilt included):
  "refine":   start from the depth box and refine (fast: tens of ms per object)
  "register": search all rotations from the object's mask (slow: about a second per object)
Uses one camera with depth (the top camera when it has depth).
"""
from __future__ import annotations

import io
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

URL = os.environ.get("ROBOHACK_FOUNDATIONPOSE_URL", "http://127.0.0.1:8701")
MESH_DIR = Path(__file__).resolve().parent.parent / "assets" / "meshes"
BOX_WORDS = ("cube", "block", "box", "brick", "rack")
MODES = ("off", "refine", "register")


def service_status(timeout_s: float = 0.5) -> dict:
    """The FoundationPose service's /health, or why it can't be reached."""
    try:
        with urllib.request.urlopen(f"{URL}/health", timeout=timeout_s) as r:
            return {"running": True, **json.loads(r.read())}
    except (OSError, ValueError) as e:
        return {"running": False, "error": str(e)}


def mesh_for(label: str) -> Path | None:
    stem = label.strip().lower().replace(" ", "_")
    for ext in ("ply", "obj", "stl"):
        p = MESH_DIR / f"{stem}.{ext}"
        if p.exists():
            return p
    return None


def is_box(label: str) -> bool:
    return any(w in label.lower() for w in BOX_WORDS)


def _quat(R: np.ndarray) -> list[float]:
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [round(float(v), 4) for v in (w, x, y, z)]


def _tilt_deg(R: np.ndarray) -> float:
    """Angle between the object's most vertical axis and the base frame's z (0 = upright)."""
    return float(np.degrees(np.arccos(np.clip(np.abs(R[2, :]).max(), -1, 1))))


_BOX_SYMS = [np.diag(d) for d in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))]


def canonical_box_rotation(R: np.ndarray, ref: np.ndarray, size: np.ndarray, tol: float = 0.1) -> np.ndarray:
    """A box looks the same turned 180 deg about any of its axes (and 90 deg about an axis
    whose two other sides are about equal). Of those equivalent rotations, return the one
    closest to `ref` (the upright depth box), so reported poses don't flip between frames."""
    syms = list(_BOX_SYMS)
    for a in range(3):  # 90 deg about axis a when the other two sides match
        b, c = [i for i in range(3) if i != a]
        if abs(size[b] - size[c]) < tol * max(size[b], size[c]):
            Q = np.zeros((3, 3)); Q[a, a] = 1; Q[b, c] = -1; Q[c, b] = 1
            syms += [S @ Q for S in list(syms)]
    return max((R @ S for S in syms), key=lambda Rs: np.trace(Rs.T @ ref))


MAX_TILT_DEG, MAX_MOVE_MM = 10.0, 15.0


def _check(d: dict, p: np.ndarray, tilt_deg: float) -> str:
    """'ok', or why this 6D result should not be trusted over the depth box. Live tests on
    2026-12-13 (top camera, objects 10-60 px wide): wrong fits tilted upright objects by
    10-35 deg and/or moved them more than 15 mm, while correct fits (replay) stayed within
    ~1 deg and ~3 mm. A genuinely tilted object is flagged too: check it by eye."""
    why = []
    if tilt_deg > MAX_TILT_DEG:
        why.append(f"tilted over {MAX_TILT_DEG:.0f} deg")
    if np.linalg.norm(p - np.asarray(d["pos_m"])) * 1e3 > MAX_MOVE_MM:
        why.append(f"moved over {MAX_MOVE_MM:.0f} mm from the depth box")
    return "ok" if not why else "unsure: " + ", ".join(why)


def add_6d(out: dict, frames: list, scene, T_base_cam_of, mode: str = "refine",
           iterations: int = 3, timeout_s: float = 20.0) -> None:
    """Add "pose6d" to the objects in `out` that have a known shape. Errors go in out["pose6d_error"]."""
    if mode == "off" or scene is None:
        return
    vi = next((i for i, f in enumerate(frames) if f.camera == "top"), 0 if frames else None)
    if vi is None:
        return
    f = frames[vi]
    T_bc = T_base_cam_of(f.camera)
    T_cb = np.linalg.inv(T_bc)
    labels_px = scene.labels_px[vi]
    by_id = {o.id: o for o in scene.objects}
    objs, masks, meshes, sent = [], [], {}, []
    for d in out["objects"]:
        o = by_id.get(d["id"])
        mesh = mesh_for(d["label"])
        if o is None or not (mesh or is_box(d["label"])):
            continue
        m = labels_px == o.id
        if m.sum() < 30:  # this camera barely sees it
            continue
        ob = {"key": str(d["id"]), "extents": [float(v) for v in o.size_m],
              "color": f.rgb[m].mean(0).round().tolist(), "init_cam": (T_cb @ o.T_base_obj).tolist(),
              "mode": mode, "mesh": None}
        if mesh is not None:
            ob["mesh"] = len(meshes)
            meshes[f"mesh_{len(meshes)}"] = mesh
        objs.append(ob)
        masks.append(m)
        sent.append(d)
    if not objs:
        return
    depth = np.nan_to_num(f.depth_m.astype(np.float32), nan=0.0)
    arrays = {"rgb": f.rgb, "depth": depth, "K": np.array([[f.K.fx, 0, f.K.cx], [0, f.K.fy, f.K.cy], [0, 0, 1]]),
              "masks": np.stack(masks).astype(np.uint8),
              "meta": np.array(json.dumps({"iterations": iterations, "objects": objs}))}
    for k, p in meshes.items():
        arrays[k] = np.frombuffer(p.read_bytes(), np.uint8)
        arrays[f"{k}_type"] = np.array(p.suffix[1:])
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    t = time.perf_counter()
    try:
        req = urllib.request.Request(f"{URL}/pose", data=buf.getvalue(), method="POST",
                                     headers={"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            res = json.loads(r.read())
    except (urllib.error.URLError, OSError, ValueError) as e:
        detail = e.read().decode()[:300] if isinstance(e, urllib.error.HTTPError) else str(e)
        out["pose6d_error"] = f"FoundationPose service: {detail}"
        return
    out.setdefault("timing_ms", {})["pose6d_ms"] = round((time.perf_counter() - t) * 1e3, 1)
    by_key = {r["key"]: r for r in res["results"]}
    for d in sent:
        r = by_key.get(str(d["id"]))
        if r is None:
            continue
        T = T_bc @ np.asarray(r["pose_cam"])
        R, p = T[:3, :3], T[:3, 3]
        o = by_id[d["id"]]
        if not mesh_for(d["label"]):
            R = canonical_box_rotation(R, o.T_base_obj[:3, :3], o.size_m)
        d["pose6d"] = {
            "method": f"foundationpose-{r['mode']}", "camera": f.camera, "ms": r["ms"],
            "pos_m": p.round(4).tolist(), "quat_wxyz": _quat(R),
            "R": R.round(5).tolist(), "tilt_deg": round(_tilt_deg(R), 1),
            "shape": "mesh" if mesh_for(d["label"]) else "box",
            "moved_mm": round(float(np.linalg.norm(p - np.asarray(d["pos_m"]))) * 1e3, 1),
            "check": _check(d, p, _tilt_deg(R)),
            "turned_deg": round(float(np.degrees(np.arccos(np.clip(
                (np.trace(R.T @ o.T_base_obj[:3, :3]) - 1) / 2, -1, 1)))), 1),
        }

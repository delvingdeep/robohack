"""One fused perception request: several camera frames + joints -> JSON result.

Shared by the local CLI (robohack.pose.live) and the cloud server so both give the same
answer. `masks_for` lets the server plug in image-model masks per camera.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

from robohack.pose.calib import StationCalib
from robohack.pose.camera import RGBD
from robohack.pose.scene import Scene, View, perceive_views

NEAR_CLIP = {"top": 0.07, "left": 0.15, "right": 0.15}  # wrist cameras: drop the fingers


def _hybrid(views: list[View], exclude) -> Scene:
    """Geometry from depth, names from the model masks.

    Depth gives each object's full extent (every face any camera saw); model masks tend to
    miss shaded sides and edges, which biases poses by 0.5-2 cm. So objects come from depth
    and take the label of the masks that cover them, voted across cameras. Masks that cover
    no depth object (flat or thin parts depth cannot separate from the table) are added
    from the masks alone, and so are objects that touch: a depth blob holding two or more
    separate masks is rebuilt from those masks."""
    scene = perceive_views([View(v.frame, v.T_base_cam, None, v.near_clip_m) for v in views], exclude=exclude)
    used: list[set[int]] = [set() for _ in views]
    split: set[int] = set()
    for o in scene.objects:
        # Touching objects are one blob in depth. If one camera's model masks put two or more
        # separate objects mostly inside this blob, rebuild those from their masks instead.
        for vi, v in enumerate(views):
            px = scene.labels_px[vi] == o.id
            if not px.any():
                continue
            inside = sorted(
                [mi for mi, (m, _, _) in enumerate(v.masks or [])
                 if m.shape == px.shape and m.sum() and (px & m).sum() >= 0.6 * m.sum()],
                key=lambda mi: v.masks[mi][2], reverse=True,
            )
            distinct: list[int] = []
            for mi in inside:
                mi_m = v.masks[mi][0]
                if all(int((mi_m & v.masks[mj][0]).sum()) < 0.5 * min(int(mi_m.sum()), int(v.masks[mj][0].sum()))
                       for mj in distinct):
                    distinct.append(mi)
            if len(distinct) >= 2:
                covered = np.zeros_like(px)
                for mi in distinct:
                    covered |= px & v.masks[mi][0]
                if int(covered.sum()) >= 0.5 * px.sum():
                    split.add(o.id)
                    break
    scene.objects = [o for o in scene.objects if o.id not in split]
    for o in scene.objects:
        votes: dict[str, float] = {}
        for vi, v in enumerate(views):
            px = scene.labels_px[vi] == o.id
            n = int(px.sum())
            if not n:
                continue
            for mi, (m, label, score) in enumerate(v.masks or []):
                if m.shape != px.shape:
                    continue
                ov = int((px & m).sum())
                if ov >= 0.3 * min(n, int(m.sum()) or 1):
                    votes[label] = votes.get(label, 0.0) + ov * score
                    used[vi].add(mi)
        if votes:
            o.label = max(votes, key=votes.get)
            o.score = round(votes[o.label] / sum(votes.values()), 3)
    leftover = [[m for mi, m in enumerate(v.masks or []) if mi not in used[vi]] for vi, v in enumerate(views)]
    for oid in split:  # their pixels no longer belong to a depth object
        for lab in scene.labels_px:
            lab[lab == oid] = 0
    if any(leftover):
        extra = perceive_views([View(v.frame, v.T_base_cam, lo or None, v.near_clip_m)
                                for v, lo in zip(views, leftover)], exclude=exclude, min_height=0.002)
        next_id = max((o.id for o in scene.objects), default=0) + 1
        for e in extra.objects:
            if e.label == "object":  # a view without leftover masks fell back to depth: skip
                continue
            if any(np.linalg.norm(e.T_base_obj[:2, 3] - o.T_base_obj[:2, 3]) < 0.5 * max(o.size_m[:2]) for o in scene.objects):
                continue
            old_id = e.id
            e.id, next_id = next_id, next_id + 1
            for vi in range(len(views)):
                scene.labels_px[vi][extra.labels_px[vi] == old_id] = e.id
            scene.objects.append(e)
    return scene


def perceive_request(bodies: dict[str, bytes | RGBD], request: dict, calib: StationCalib,
                     masks_for: Callable[[RGBD], list] | None = None) -> tuple[dict, list[RGBD], Scene | None]:
    t0 = time.perf_counter()
    arm = request.get("arm", "left")
    if arm not in ("left", "right"):
        raise ValueError("arm must be left or right")
    joints = request.get("joints")
    frames, views, skipped = [], [], {}
    for cam, body in bodies.items():
        if cam not in NEAR_CLIP:
            raise ValueError(f"unknown camera {cam}")
        f = body if isinstance(body, RGBD) else RGBD.from_npz(body, camera=cam)
        if f.depth_m is None or f.K is None:
            skipped[cam] = "no depth (relay in RGB-only mode)"
            continue
        if cam != "top" and joints is None:
            skipped[cam] = "wrist camera needs live joints"
            continue
        T = calib.base_T_camera(cam, arm, joints)
        frames.append(f)
        views.append(View(f, T, masks_for(f) if masks_for else None, NEAR_CLIP[cam]))
    if not views:
        raise ValueError(f"no usable camera: {skipped}")

    stamps = [f.captured_at for f in frames]
    skew = max(stamps) - min(stamps) if len(stamps) > 1 else 0.0
    if skew > request.get("max_skew_s", 0.10):
        raise ValueError(f"frames {skew * 1e3:.0f} ms apart; refusing to fuse")
    exclude = calib.arm_segments(joints, arm) if (joints is not None and request.get("mask_arms", True)) else None

    fusion = request.get("fusion", "hybrid") if masks_for else "depth"
    if fusion == "hybrid":
        scene = _hybrid(views, exclude)
    else:  # "depth" (no masks) or "masks" (object extents straight from the model masks)
        scene = perceive_views(views, exclude=exclude)
    ws = calib.workspace_in_base(arm)
    cams = [f.camera for f in frames]
    objs = []
    for o in scene.objects:
        d = o.as_dict(ws)
        d["seen_by"] = [cams[i] for i in (o.seen_by or [])]
        objs.append(d)
    out = {
        "frame_id": f"{arm}_base",
        "cameras": {f.camera: {"captured_at": f.captured_at, "sequence": f.meta.get("sequence")} for f in frames},
        "skipped": skipped, "skew_ms": round(skew * 1e3, 1),
        "mode": fusion,
        "arms_masked": exclude is not None, "joints_source": request.get("joints_source"),
        "table": {"normal": scene.plane.normal.round(5).tolist(),
                  "height_m": round(float(-scene.plane.d / scene.plane.normal[2]), 4),
                  "fit_rms_m": round(scene.plane.inlier_rms_m, 4)},
        "objects": objs,
        "free_spot": scene.free_spot(request.get("footprint_m", 0.06), ws),
        "timing_ms": {"geometry_ms": round((time.perf_counter() - t0) * 1e3, 1)},
    }
    return out, frames, scene

"""Debug picture of a perceived scene: camera image with object masks and ids, plus the
top-down table map (grey = table seen, white = occupied, red dot = suggested free spot)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from robohack.pose.camera import RGBD
from robohack.pose.scene import Scene

_COLORS = np.array([[230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48],
                    [145, 30, 180], [70, 240, 240], [240, 50, 230], [210, 245, 60], [0, 128, 128]], np.uint8)


def render(frame: RGBD, scene: Scene, free: dict | None = None, view: int = 0) -> Image.Image:
    img = frame.rgb.astype(np.float32)
    lab = scene.labels_px[view]
    tint = _COLORS[(lab - 1) % len(_COLORS)].astype(np.float32)
    img[lab > 0] = 0.45 * img[lab > 0] + 0.55 * tint[lab > 0]
    cam = Image.fromarray(img.astype(np.uint8))
    d = ImageDraw.Draw(cam)
    for o in scene.objects:
        if o.bbox_by_view is not None and view not in o.bbox_by_view:
            continue
        x0, y0, x1, y1 = o.bbox_by_view[view] if o.bbox_by_view else o.bbox_px
        c = tuple(int(v) for v in _COLORS[(o.id - 1) % len(_COLORS)])
        d.rectangle([x0, y0, x1, y1], outline=c)
        L, W, H = (o.size_m * 100).round(1)
        d.text((x0 + 2, y0 + 2), f"{o.id} {o.label} {L}x{W}x{H}cm", fill=(255, 255, 255))

    # Top-down map, table x up, table y left (matches looking down from above the robot).
    occ, seen = scene.occupancy, scene.seen
    m = np.zeros(occ.shape + (3,), np.uint8)
    m[seen] = (90, 90, 90)
    m[occ] = (255, 255, 255)
    top = Image.fromarray(np.ascontiguousarray(m.transpose(1, 0, 2)[::-1, ::-1]))  # rows = -x, cols = -y
    if free is not None:
        table_inv = np.linalg.inv(scene.table)
        xy = (table_inv @ np.array([*free["pos_m"], 1.0]))[:2]
        j, i = ((xy - scene.grid_origin_xy) / scene.cell_m).astype(int)
        h, w = occ.shape
        px, py = (h - 1) - i, (w - 1) - j  # same flips as the map image
        r = max(2, int(free["free_radius_m"] / scene.cell_m))
        ImageDraw.Draw(top).ellipse([px - r, py - r, px + r, py + r], outline=(255, 60, 60), width=2)
    top = top.resize((int(top.width * frame.rgb.shape[0] / top.height), frame.rgb.shape[0]), Image.NEAREST)
    out = Image.new("RGB", (cam.width + top.width + 4, cam.height))
    out.paste(cam, (0, 0))
    out.paste(top, (cam.width + 4, 0))
    return out

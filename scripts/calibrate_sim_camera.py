"""Place the known scene's objects from one overhead frame, and check the sim against it.

    uv run python scripts/calibrate_sim_camera.py --frame top.jpg [--out overlay.png] [--fit-colors]

1. Back-projects the pixel picks below through the sim's overhead camera onto the
   table plane (at each object's top height) and prints table positions, sizes and
   yaws to copy into robohack/sim/layout.py.
2. With --fit-colors, tunes every colour in layout.COLORS so the rendered overhead
   view matches the real frame (median colour per object, on eroded masks so small
   misalignments don't matter) and writes robohack/assets/station/sim_colors.json.
3. Renders the sim's overhead camera and writes it side by side with, and blended
   over, the real frame, so camera pose, field of view, layout and colour can be checked.

Grab a frame from the relay (16 = overhead) with the Jetson tunnel up, e.g.
    curl -o top.jpg http://127.0.0.1:18089/16/snapshot.jpg
The picks are for the 640x360 frame of 2026-12-13, kept in
robohack/assets/station/reference/top_20261213.jpg; re-pick them if the layout changes.
"""

from __future__ import annotations

import argparse
import math

import json
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageFilter

from robohack.sim import layout
from robohack.sim.layout import TABLE_Z
from robohack.sim.scene import build_model

# The real arms are not where the sim's are (the joint state of the frame is unknown), so
# their colours are fitted from fixed patches instead: key -> (u0, v0, u1, v1) on the real frame.
REAL_PATCHES = {
    "robot": [(150, 245, 172, 285), (480, 240, 500, 270)],
    "housing": [(148, 186, 172, 196), (504, 180, 528, 190)],
    "frame": [(60, 305, 100, 330)],  # bare aluminium left of the left arm
}
SKIP_FIT = {"hex_key", "steel", "apple"}  # too thin, or half out of frame

# name -> (top height above table [m], list of (u, v) pixels)
PICKS = {
    "tray_center": (0.03, [(225, 183)]),
    "tray_rim_lr": (0.03, [(163, 183), (287, 183)]),
    "orange_block": (0.045, [(376, 145), (414, 170), (396.7, 196), (360, 170)]),  # top-face corners
    "blue_cube": (0.04, [(346, 117.3)]),
    "red_cube": (0.04, [(513.3, 73.3)]),
    "orange_cube": (0.04, [(533.3, 71.7)]),
    "purple_cube": (0.03, [(516.7, 124)]),
    "button_center": (0.058, [(451.7, 138.3)]),
    "button_base_lr": (0.034, [(426.7, 143), (476.7, 143)]),
    "hex_key_large": (0.008, [(239.3, 93.3), (291.7, 105.7), (242.7, 77.3)]),  # bend, long end, short end
    "hex_key_mid": (0.006, [(397, 137), (368.3, 139.3), (398.3, 144)]),
    "hex_key_small": (0.005, [(339.3, 137.7), (316.7, 136), (339.3, 143.3)]),
    "hex_key_right": (0.006, [(497.7, 155), (534.3, 154), (498.3, 167.3)]),
    "screwdriver": (0.026, [(633.3, 115), (598.3, 85), (586.7, 70.7)]),  # handle end, ferrule, tip
    "apple": (0.08, [(630, 48.3)]),
    "control_box_top": (0.22, [(272, 270)]),
    "table_left_edge": (0.0, [(100, 60), (100, 230)]),
    "side_table_edge": (0.0, [(566.7, 40), (600, 220)]),
    "image_top_row": (0.0, [(320, 0)]),
}


def pixel_ray(model: mujoco.MjModel, data: mujoco.MjData, cam: str, u: float, v: float, w: int, h: int):
    cid = model.camera(cam).id
    f = (h / 2) / math.tan(math.radians(model.cam_fovy[cid]) / 2)
    d_cam = np.array([(u + 0.5 - w / 2) / f, -(v + 0.5 - h / 2) / f, -1.0])
    return data.cam_xpos[cid].copy(), data.cam_xmat[cid].reshape(3, 3) @ d_cam


def to_table(model, data, u, v, height, w=640, h=360) -> np.ndarray:
    origin, d = pixel_ray(model, data, "top", u, v, w, h)
    t = (TABLE_Z + height - origin[2]) / d[2]
    return (origin + t * d)[:2]


def _groups(model: mujoco.MjModel) -> dict[str, np.ndarray]:
    """Geom ids per colour key, matched by the rgba each geom was built with."""
    out = {}
    for key, rgba in layout.COLORS.items():
        ids = np.where(np.all(np.isclose(model.geom_rgba, rgba, atol=1e-6), axis=1))[0]
        if len(ids):
            out[key] = ids
    return out


def fit_colors(model, data, real: np.ndarray, iters: int = 5, erode_px: int = 3) -> dict[str, list[float]]:
    h, w = real.shape[:2]
    groups = _groups(model)
    seg_r = mujoco.Renderer(model, h, w)
    seg_r.enable_segmentation_rendering()
    seg_r.update_scene(data, "top")
    seg = seg_r.render()
    geom_ids = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
    masks = {}
    for key, ids in groups.items():
        m = Image.fromarray((np.isin(geom_ids, ids) * 255).astype(np.uint8))
        m = np.asarray(m.filter(ImageFilter.MinFilter(2 * erode_px + 1))) > 0
        m[:30, :250] = False  # the relay's timestamp box
        if key in REAL_PATCHES or (key not in SKIP_FIT and m.sum() >= 30):
            masks[key] = m
    real_f = real.astype(float)
    renderer = mujoco.Renderer(model, h, w)
    for it in range(iters):
        renderer.update_scene(data, "top")
        sim = renderer.render().astype(float)
        worst, errs = 0.0, {}
        for key, m in masks.items():
            if key in REAL_PATCHES:
                target = np.median(np.concatenate([real_f[v0:v1, u0:u1].reshape(-1, 3)
                                                   for u0, v0, u1, v1 in REAL_PATCHES[key]]), 0)
                got = np.median(sim[m], 0) if m.any() else None
            else:
                target, got = np.median(real_f[m], 0), np.median(sim[m], 0)
            if got is None:
                continue
            ratio = (target + 2) / (got + 2)
            errs[key] = float(np.abs(target - got).max())
            worst = max(worst, errs[key])
            ids = groups[key]
            rgb = np.clip(model.geom_rgba[ids[0], :3] * ratio, 0.005, 1.0)
            model.geom_rgba[ids, :3] = rgb
        print(f"  colour fit pass {it + 1}: worst channel error {worst:.0f}/255 over {len(masks)} groups")
    print("  final error per group (max channel, /255): " + ", ".join(f"{k} {e:.0f}" for k, e in sorted(errs.items())))
    return {key: [round(float(v), 4) for v in model.geom_rgba[ids[0]]] for key, ids in groups.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", required=True)
    ap.add_argument("--out", default="sim_overlay.png")
    ap.add_argument("--key", default="park", help="arm keyframe to render (the real arms looked parked)")
    ap.add_argument("--fit-colors", action="store_true")
    args = ap.parse_args()

    model = build_model()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(args.key).id)
    mujoco.mj_forward(model, data)

    for name, (hgt, px) in PICKS.items():
        pts = np.array([to_table(model, data, u, v, hgt) for u, v in px])
        line = f"{name:16s} " + "  ".join(f"({x:+.3f}, {y:+.3f})" for x, y in pts)
        if len(pts) == 2:
            line += f"   span {np.linalg.norm(pts[1] - pts[0]):.3f}"
        if len(pts) == 3:  # L shape: bend, long end, short end
            a, b = pts[1] - pts[0], pts[2] - pts[0]
            line += f"   long {np.linalg.norm(a):.3f} short {np.linalg.norm(b):.3f} yaw {math.atan2(a[1], a[0]):+.2f}"
        if len(pts) == 4:
            c = pts.mean(0)
            e1, e2 = pts[1] - pts[0], pts[2] - pts[1]
            line += (f"   center ({c[0]:+.3f}, {c[1]:+.3f}) edges {np.linalg.norm(e1):.3f} x {np.linalg.norm(e2):.3f}"
                     f" yaw {math.atan2(e1[1], e1[0]):+.2f}")
        print(line)

    real = np.asarray(Image.open(args.frame).convert("RGB"))
    h, w = real.shape[:2]
    if args.fit_colors:
        colors = fit_colors(model, data, real)
        layout.COLORS_FILE.write_text(json.dumps({
            "source": f"scripts/calibrate_sim_camera.py --fit-colors --frame {Path(args.frame).name}",
            "fitted": time.strftime("%Y-%m-%d"),
            "colors": colors,
        }, indent=1) + "\n")
        print(f"colours -> {layout.COLORS_FILE}")
    renderer = mujoco.Renderer(model, h, w)
    renderer.update_scene(data, "top")
    sim = renderer.render()
    blend = (0.5 * real + 0.5 * sim).astype(np.uint8)
    Image.fromarray(np.hstack([real, sim, blend])).save(args.out)
    print(f"overlay -> {args.out}")


if __name__ == "__main__":
    main()

"""Check which arm the live joints belong to, by eye.

Grabs one top-camera snapshot and the live joints (GET only), then draws both arms'
forward-kinematics skeletons onto the image twice: yellow = joints as left,right,
green = as right,left. Whichever colour lands on the real grippers is the source's order;
set it in assets/station/live_joints.json.

    uv run python -m robohack.pose.check_arms --out arms.png
"""

from __future__ import annotations

import argparse
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from robohack.pose.calib import StationCalib, _grasp_matrices, transform
from robohack.pose.camera import RELAY
from robohack.pose.live import JOINTS_CONFIG

# Top D435 colour intrinsics as served by the relay (640x360, no distortion).
TOP_K = (455.4813, 455.5192, 320.1718, 187.0437)


def skeleton_px(calib: StationCalib, joints: list[float], arm: str) -> np.ndarray:
    fk = calib._fk
    _grasp_matrices(fk, joints)
    names = [f"{arm}_link{i}" for i in range(1, 7)] + [f"{arm}_grasp"]
    pts = np.vstack([[0, 0, 0], np.array([fk.data.body(n).xpos for n in names]) - calib.model_base_offset(arm)])
    c = transform(np.linalg.inv(calib.top[arm]), pts)
    fx, fy, cx, cy = TOP_K
    return np.stack([fx * c[:, 0] / c[:, 2] + cx, fy * c[:, 1] / c[:, 2] + cy], 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", default="teleop_bridge", help="joint source name in live_joints.json")
    ap.add_argument("--relay", default=RELAY)
    ap.add_argument("--out", type=Path, default=Path("arms.png"))
    a = ap.parse_args(argv)

    src = json.loads(JOINTS_CONFIG.read_text())["sources"][a.source]
    with urllib.request.urlopen(src["url"], timeout=3) as r:
        q = [float(x) for x in json.loads(r.read())[src["key"]]]
    with urllib.request.urlopen(f"{a.relay}/16/snapshot.jpg", timeout=5) as r:
        img = Image.open(io.BytesIO(r.read())).convert("RGB")
    calib = StationCalib()
    d = ImageDraw.Draw(img)
    for order, joints, colour in (("left,right", q, (255, 255, 0)), ("right,left", q[6:] + q[:6], (0, 255, 0))):
        for arm in ("left", "right"):
            uv = skeleton_px(calib, joints, arm)
            d.line([tuple(p) for p in uv], fill=colour, width=3)
            g = uv[-1]
            d.ellipse([g[0] - 7, g[1] - 7, g[0] + 7, g[1] + 7], outline=colour, width=3)
            d.text((g[0] + 9, g[1] - 6), f"{arm} ({order})", fill=colour)
    img.save(a.out)
    print(f"wrote {a.out}: configured order for {a.source} is {src['order']}")


if __name__ == "__main__":
    main()

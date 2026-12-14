"""End-to-end accuracy on a rendered top-camera frame with known box poses.

Renders depth through the real overhead extrinsic and top intrinsics, then checks that
perceive() recovers each box's position, yaw and size in the left arm's base frame.
"""

import numpy as np
import pytest

from robohack.pose.calib import StationCalib
from robohack.pose.camera import RGBD, Intrinsics
from robohack.pose.scene import perceive

TOP_K = Intrinsics(455.4813, 455.5192, 320.1718, 187.0437, 640, 360)
TABLE_Z = -0.16
BOXES = [  # centre xy in left base frame, yaw deg, size LxWxH (m)
    ((0.40, 0.00), 30.0, (0.12, 0.05, 0.04)),
    ((0.30, -0.25), -60.0, (0.08, 0.03, 0.025)),
    ((0.55, 0.15), 0.0, (0.06, 0.06, 0.10)),
]


def _render(T_base_cam, noise_m=0.001, seed=0, K=TOP_K, camera="top"):
    x, y = K.normalized_rays()
    d_cam = np.stack([x, y, np.ones_like(x)], -1).astype(np.float64)
    R, o = T_base_cam[:3, :3], T_base_cam[:3, 3]
    d = d_cam @ R.T  # ray direction in base frame; ray param t == optical depth
    t = (TABLE_Z - o[2]) / d[..., 2]
    t[(t <= 0) | ~np.isfinite(t)] = np.inf
    for (cx, cy), yaw, (L, W, H) in BOXES:
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        Rb = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        ob = (o - np.array([cx, cy, TABLE_Z + H / 2])) @ Rb
        db = d @ Rb
        half = np.array([L, W, H]) / 2
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (-half - ob) / db, (half - ob) / db
        tn, tf = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
        hit = (tn <= tf) & (tn > 0)
        t = np.where(hit & (tn < t), tn, t)
    depth = np.where(np.isfinite(t), t, 0).astype(np.float32)
    depth += np.random.default_rng(seed).normal(0, noise_m, depth.shape).astype(np.float32) * (depth > 0)
    rgb = np.zeros(depth.shape + (3,), np.uint8)
    return RGBD(rgb, depth, K, camera, 0.0)


def test_top_camera_recovers_box_poses():
    calib = StationCalib()
    T = calib.base_T_camera("top", "left")
    scene = perceive(_render(T), T)
    assert abs(-scene.plane.d / scene.plane.normal[2] - TABLE_Z) < 0.003
    assert len(scene.objects) == len(BOXES)
    for (cx, cy), yaw, size in BOXES:
        o = min(scene.objects, key=lambda o: np.hypot(o.T_base_obj[0, 3] - cx, o.T_base_obj[1, 3] - cy))
        p = o.T_base_obj[:3, 3]
        # The camera sees only the top and one side of each box, so the centre is biased
        # towards the visible faces by at most a couple of cm; height is exact.
        assert np.hypot(p[0] - cx, p[1] - cy) < 0.02, (p, cx, cy)
        got_yaw = np.degrees(np.arctan2(o.T_base_obj[1, 0], o.T_base_obj[0, 0]))
        dyaw = (got_yaw - yaw + 90) % 180 - 90  # boxes are symmetric under 180 deg
        if abs(size[0] - size[1]) > 0.01:
            assert abs(dyaw) < 4.0, (got_yaw, yaw)
        assert abs(o.size_m[2] - size[2]) < 0.004, (o.size_m, size)
        assert abs(p[2] - (TABLE_Z + size[2] / 2)) < 0.004


def test_masks_path_matches_depth_path():
    calib = StationCalib()
    T = calib.base_T_camera("top", "left")
    frame = _render(T)
    depth_scene = perceive(frame, T)
    masks = [(depth_scene.labels_px[0] == o.id, f"box{o.id}", 0.9) for o in depth_scene.objects]
    mask_scene = perceive(frame, T, masks=masks)
    for a, b in zip(depth_scene.objects, mask_scene.objects):
        assert np.allclose(a.T_base_obj[:3, 3], b.T_base_obj[:3, 3], atol=0.004)
        assert b.label.startswith("box")


def look_at(eye, target):
    """Camera pose (optical frame: x right, y down, z forward) in the base frame."""
    z = np.asarray(target, float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T[:3, 3] = eye
    return T


SIDE_K = Intrinsics(326.36, 325.99, 320.0, 180.0, 640, 360, (-0.0513, 0.0625, -0.0007, 0.00005, -0.0217))
SIDE_VIEWS = [  # a high side view and a low front view, D405-like intrinsics with distortion
    look_at(np.array([0.35, 0.55, 0.25]), [0.42, -0.02, -0.16]),
    look_at(np.array([0.05, -0.05, 0.05]), [0.45, -0.02, -0.16]),
]


def _match(objects, cx, cy):
    return min(objects, key=lambda o: np.hypot(o.T_base_obj[0, 3] - cx, o.T_base_obj[1, 3] - cy))


def test_view_agnostic_poses():
    """Each camera alone and all fused give the same object poses (within partial-view limits)."""
    from robohack.pose.scene import View, perceive_views

    T_top = StationCalib().base_T_camera("top", "left")
    cams = [(T_top, TOP_K, "top")] + [(T, SIDE_K, f"side{i}") for i, T in enumerate(SIDE_VIEWS)]
    frames = [_render(T, K=K, camera=c, seed=i) for i, (T, K, c) in enumerate(cams)]
    singles = [perceive_views([View(f, T)]) for f, (T, _, _) in zip(frames, cams)]
    fused = perceive_views([View(f, T) for f, (T, _, _) in zip(frames, cams)])
    assert len(fused.objects) == len(BOXES)
    for (cx, cy), yaw, size in BOXES:
        o = _match(fused.objects, cx, cy)
        assert np.hypot(o.T_base_obj[0, 3] - cx, o.T_base_obj[1, 3] - cy) < 0.01
        assert abs(o.size_m[2] - size[2]) < 0.005
        assert len(o.seen_by) >= 2
        for sc in singles:
            s = _match(sc.objects, cx, cy)
            # a single oblique camera sees only some faces of a box: allow a few cm
            assert np.linalg.norm(s.T_base_obj[:3, 3] - o.T_base_obj[:3, 3]) < 0.03


def test_fused_masks_merge_across_views():
    from robohack.pose.scene import View, perceive_views

    T_top = StationCalib().base_T_camera("top", "left")
    views = []
    for i, (T, K) in enumerate([(T_top, TOP_K), (SIDE_VIEWS[0], SIDE_K)]):
        f = _render(T, K=K, seed=i)
        sc = perceive_views([View(f, T)])
        masks = [(sc.labels_px[0] == o.id, "box", 0.9) for o in sc.objects]  # same class, separate instances
        views.append(View(f, T, masks))
    fused = perceive_views(views)
    assert len(fused.objects) == len(BOXES)
    assert all(len(o.seen_by) == 2 for o in fused.objects)


def test_arm_masking_removes_points_near_the_arm():
    from robohack.pose.scene import View, perceive_views

    T = StationCalib().base_T_camera("top", "left")
    f = _render(T)
    (cx, cy), _, (L, W, H) = BOXES[0]
    arm = [(np.array([cx, cy, -0.16]), np.array([cx, cy, 0.1]), 0.09)]  # capsule over box 0
    sc = perceive_views([View(f, T)], exclude=arm)
    assert len(sc.objects) == len(BOXES) - 1
    assert all(np.hypot(o.T_base_obj[0, 3] - cx, o.T_base_obj[1, 3] - cy) > 0.05 for o in sc.objects)


def test_arm_segments_cover_both_arms():
    calib = StationCalib()
    park = __import__("json").loads((calib.assets / "poses.json").read_text())["park_pose"]
    joints = park[:6] + park[7:13] if len(park) == 14 else park
    segs = calib.arm_segments(joints, "left")
    assert len(segs) == 18  # per arm: 7 links + wrist-camera mount + camera body
    right_base = segs[9][0]
    assert abs(right_base[1] + calib.wrist_meta["calibration_base_spacing_m"]) < 0.02


def test_joint_order_mapping():
    from robohack.pose.live import JOINTS_CONFIG, to_calibration_order
    import json as _json

    q = list(range(12))
    assert to_calibration_order(q, "left,right") == q
    assert to_calibration_order(q, "right,left") == q[6:] + q[:6]
    with pytest.raises(ValueError):
        to_calibration_order(q, "up,down")
    cfg = _json.loads(JOINTS_CONFIG.read_text())["sources"]
    assert cfg["teleop_bridge"]["order"] == "right,left"


def test_hybrid_takes_geometry_from_depth_and_names_from_masks():
    """Masks that miss each object's edges (as SAM does on shaded sides) still give
    depth-accurate poses, with the mask's label on every object."""
    from scipy.ndimage import binary_erosion

    from robohack.pose import replay
    from robohack.pose.fuse import perceive_request

    calib = StationCalib()
    frames, joints, truth = replay.frames(t=0.0, calib=calib)
    req = {"arm": "left", "joints": joints, "mask_arms": False}
    depth_out, _, depth_scene = perceive_request(frames, req, calib)
    names = {}
    for o in depth_out["objects"]:
        t = min(truth, key=lambda t: np.hypot(t["pos_m"][0] - o["pos_m"][0], t["pos_m"][1] - o["pos_m"][1]))
        names[o["id"]] = t["label"]
    view_of = {c: i for i, c in enumerate(frames)}

    def masks_for(frame):  # shrunken masks: about 4 px lost all round
        lab = depth_scene.labels_px[view_of[frame.camera]]
        return [(binary_erosion(lab == i, iterations=4), names[i], 0.8) for i in names if (lab == i).any()]

    for fusion, limit_mm in (("hybrid", 3.0), ("masks", None)):
        out, _, _ = perceive_request(frames, {**req, "fusion": fusion}, calib, masks_for)
        assert out["mode"] == fusion
        errs = []
        for o in out["objects"]:
            t = next(t for t in truth if t["label"] == o["label"])
            errs.append(1000 * np.linalg.norm(np.subtract(t["pos_m"], o["pos_m"])))
        if limit_mm:  # hybrid: every object, depth accuracy (masks alone can lose small ones)
            assert sorted(o["label"] for o in out["objects"]) == sorted(t["label"] for t in truth)
            assert max(errs) < limit_mm, errs
        else:
            masks_err = max(errs)
    assert masks_err > 3.0  # the shrunken masks alone are measurably worse


def test_hybrid_splits_touching_objects_using_masks():
    """Two boxes side by side are one blob in depth; two masks split them again."""
    from robohack.pose import replay
    from robohack.pose.fuse import perceive_request

    calib = StationCalib()
    saved = list(replay.SCENE)
    try:
        replay.SCENE[:] = [replay.Item("left box", (200, 40, 40), (0.45, -0.20), 0, (0.06, 0.05, 0.05)),
                           replay.Item("right box", (40, 160, 60), (0.45, -0.25), 0, (0.06, 0.05, 0.05))]
        frames, joints, truth = replay.frames(("top",), t=0.0, calib=calib)
    finally:
        replay.SCENE[:] = saved
    req = {"arm": "left", "mask_arms": False}
    depth_out, _, depth_scene = perceive_request(frames, req, calib)
    assert len(depth_out["objects"]) == 1  # touching: one blob

    T = calib.base_T_camera("top", "left")
    P = (frames["top"].points_camera().reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]).reshape(360, 640, 3)
    blob = depth_scene.labels_px[0] > 0

    def masks_for(frame):  # split the blob where the two boxes meet (y = -0.225)
        return [(blob & (P[..., 1] > -0.225), "left box", 0.9), (blob & (P[..., 1] <= -0.225), "right box", 0.9)]

    out, _, split_scene = perceive_request(frames, req, calib, masks_for)
    assert sorted(o["label"] for o in out["objects"]) == ["left box", "right box"]
    for o in out["objects"]:
        assert (split_scene.labels_px[0] == o["id"]).sum() > 30  # pixel labels preserved for overlay & 6D
        t = next(t for t in truth if t["label"] == o["label"])
        assert np.hypot(o["pos_m"][0] - t["pos_m"][0], o["pos_m"][1] - t["pos_m"][1]) < 0.01

    # Two overlapping masks on the same single object (e.g. "cube" and "block") must NOT split its depth blob.
    frames1, _, truth1 = replay.frames(("top",), t=0.0, calib=calib)
    _, _, ds1 = perceive_request(frames1, req, calib)
    m0 = ds1.labels_px[0] == 1
    out_dup, _, sc_dup = perceive_request(frames1, req, calib, lambda f: [(m0, "cube", 0.9), (m0, "block", 0.7)])
    cube_objs = [o for o in out_dup["objects"] if o["label"] in ("cube", "block")]
    assert len(cube_objs) == 1 and cube_objs[0]["label"] == "cube"
    assert (sc_dup.labels_px[0] == cube_objs[0]["id"]).sum() == m0.sum()

"""Trajectory planner on the synthetic station scene (plans only; nothing is sent to a robot)."""
import numpy as np
import pytest

from robohack.plan.planner import Planner
from robohack.pose import replay
from robohack.pose.calib import StationCalib, transform
from robohack.pose.fuse import perceive_request


@pytest.fixture(scope="module")
def scene():
    calib = StationCalib()
    frames, joints, _ = replay.frames(("top",), t=0.0, calib=calib)
    out, _, _ = perceive_request(frames, {"arm": "left", "joints": joints, "mask_arms": False}, calib)
    return calib, Planner(calib), out, np.asarray(joints, float)


def test_plans_reach_objects_within_station_limits(scene):
    calib, pl, out, q0 = scene
    plans = [(o, pl.plan_pick_place(out, list(q0), o["id"])) for o in out["objects"]]
    ok = [(o, p) for o, p in plans if p.feasible]
    assert len(ok) >= 4, [p.reasons for _, p in plans]
    for o, p in ok:
        q, t = np.asarray(p.q), np.asarray(p.t)
        assert (q >= pl.lo - 1e-6).all() and (q <= pl.hi + 1e-6).all()          # joint limits
        step = np.abs(np.diff(q, axis=0)).max(axis=1)
        assert step.max() <= pl.max_step + 1e-6                                   # station step limit
        speed = step / np.maximum(np.diff(t), 1e-9)
        assert speed.max() <= pl.vmax * 1.05                                      # station speed limit
        other = slice(6, 12) if p.arm == "left" else slice(0, 6)
        assert np.allclose(q[:, other], q0[other])                                # other arm still
        grasp = next(w for w in p.waypoints if w["name"] == "grasp")
        W = pl._world_T_frame(p.arm, "left")
        tip = transform(np.linalg.inv(W), pl._tcp(np.asarray(grasp["q"]), p.arm)[0][None])[0]
        assert np.hypot(*(tip[:2] - np.asarray(o["pos_m"][:2]))) < 0.005           # gripper on the object
        assert min(v for v in p.min_clearance_m.values() if v is not None) > 0.0


def test_unreachable_object_is_reported(scene):
    _, pl, out, q0 = scene
    far = {**out, "objects": out["objects"] + [{"id": 999, "label": "far", "pos_m": [1.4, 0.0, -0.14],
                                                 "yaw_deg": 0.0, "size_m": [0.04, 0.04, 0.04]}]}
    p = pl.plan_pick_place(far, list(q0), 999)
    assert not p.feasible and any("out of reach" in r for r in p.reasons)

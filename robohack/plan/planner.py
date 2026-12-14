"""Pick-and-place trajectory planning from the perceived scene. Plans only: nothing here
sends commands to the robot.

Given the perception result (objects and table in one arm's base frame) and the 12 current
joints, plans for one arm:

    start -> above object -> grasp -> lift -> above target -> place -> retreat

- IK on the station's MuJoCo model (damped least squares, joint limits enforced), gripper
  pointing straight down and turned to the object's yaw (4 candidate turns, 90 deg apart).
- Approach, lift, lowering and retreat are straight vertical lines (IK every 1 cm); the
  moves between them are joint-space.
- Timing: quintic time scaling within the station's own motion limits (safety.json:
  max joint velocity, max step between waypoints, max waypoint count).
- Checks at every sample: joint limits; table (perceived plane); other objects (boxes);
  the other arm (held at its current joints); the teleop guard's workspace box (reported,
  since the guard would refuse such a motion).

Frames: inputs and outputs are in the perception frame ("<arm>_base", z up). The model's
world differs from each arm's base frame by a translation (model_base_offset), and the two
arms' bases are related by the camera calibration, as in pose.calib.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import mujoco
import numpy as np

from robohack.pose.calib import ARMS, StationCalib, transform

# Collision radii (m): smaller than the masking capsules in calib.arm_segments, which are
# padded for calibration error. YAM motors are ~7 cm across.
LINK_R, GRIPPER_R, CAMERA_R = 0.04, 0.035, 0.03
TABLE_MARGIN_M = 0.005      # links must stay this far above the table
OBJECT_MARGIN_M = 0.01      # and this far from other objects
HOVER_M = 0.10              # height above the object / target for the approach points
LINE_STEP_M = 0.01          # IK spacing on the straight vertical lines


@dataclass
class Plan:
    feasible: bool
    arm: str
    reasons: list[str] = field(default_factory=list)    # why it is not feasible
    warnings: list[str] = field(default_factory=list)   # feasible, but worth knowing
    waypoints: list[dict] = field(default_factory=list) # named key poses
    t: list[float] = field(default_factory=list)        # sample times (s)
    q: list[list[float]] = field(default_factory=list)  # 12 joints per sample (both arms)
    tcp: list[list[float]] = field(default_factory=list)  # gripper point per sample, perception frame
    arm_chains: list[dict] = field(default_factory=list)  # link points at some samples, for display
    min_clearance_m: dict = field(default_factory=dict)
    target_xy: list[float] | None = None
    ms: float = 0.0

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def _rotvec(R: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle) of R."""
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = np.arccos(c)
    if a < 1e-6:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - a < 1e-4:  # near 180 deg: axis from the diagonal
        ax = np.sqrt(np.maximum((np.diag(R) + 1) / 2, 0))
        i = int(np.argmax(ax))
        ax = R[:, i] + np.eye(3)[i]
        return a * ax / np.linalg.norm(ax)
    return a / (2 * np.sin(a)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _seg_seg_dist(p1, q1, p2, q2) -> float:
    """Shortest distance between segments p1-q1 and p2-q2."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a < 1e-12 and e < 1e-12:
        return float(np.linalg.norm(r))
    if a < 1e-12:
        s, t = 0.0, np.clip(f / e, 0, 1)
    else:
        c = d1 @ r
        if e < 1e-12:
            t, s = 0.0, np.clip(-c / a, 0, 1)
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0:
                t, s = 0.0, np.clip(-c / a, 0, 1)
            elif t > 1:
                t, s = 1.0, np.clip((b - c) / a, 0, 1)
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))


def _box_dist(pts: np.ndarray, obj: dict) -> np.ndarray:
    """Distance from points to an object's box (pos, yaw, size), 0 inside."""
    yaw = np.radians(obj["yaw_deg"])
    local = (pts - np.asarray(obj["pos_m"])) @ _rz(yaw)
    out = np.maximum(np.abs(local) - np.asarray(obj["size_m"]) / 2, 0)
    return np.linalg.norm(out, axis=1)


class Planner:
    def __init__(self, calib: StationCalib | None = None):
        self.calib = calib or StationCalib()
        self.fk = self.calib._fk
        self.model, self.data = self.fk.model, self.fk.data
        m = self.model
        jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{a}_joint{i}") for a in ARMS for i in range(1, 7)]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jids])
        self.dofadr = np.array([m.jnt_dofadr[j] for j in jids])
        self.lo = np.array([m.jnt_range[j][0] for j in jids])
        self.hi = np.array([m.jnt_range[j][1] for j in jids])
        self.tcp_id = {a: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, self.fk.tcp[a]) for a in ARMS}
        s = self.fk.safety
        self.vmax = float(s.get("max_joint_velocity_rad_s", 0.35))
        self.max_step = float(s.get("max_adjacent_delta_rad", 0.06))
        self.max_waypoints = int(s.get("max_waypoints", 600))
        poses = json.loads((self.calib.assets / "poses.json").read_text())
        home = poses.get("home_pose") or poses.get("park_pose")
        self.home = np.array(home[:6] + home[7:13] if len(home) == 14 else home, float)

    # --- frames -------------------------------------------------------------------------
    def _world_T_frame(self, plan_arm: str, frame_arm: str) -> np.ndarray:
        """Perception frame (frame_arm's base) -> model world, through plan_arm's base."""
        T = np.eye(4)
        T[:3, 3] = self.calib.model_base_offset(plan_arm)
        return T @ np.linalg.inv(self.calib.base_T_base(frame_arm, plan_arm))

    # --- kinematics ---------------------------------------------------------------------
    def _tcp(self, q12: np.ndarray, arm: str) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[:] = 0
        self.data.qpos[self.qadr] = q12
        mujoco.mj_kinematics(self.model, self.data)
        b = self.data.body(self.fk.tcp[arm])
        return b.xpos.copy(), b.xmat.reshape(3, 3).copy()

    def ik(self, q12: np.ndarray, arm: str, p_w: np.ndarray, R_w: np.ndarray, iters: int = 150,
           pos_tol: float = 1e-3, rot_tol: float = np.radians(1.0)) -> np.ndarray | None:
        """Joints for `arm` putting its gripper at (p_w, R_w) in the model world; the other
        arm's joints are kept. None if it does not converge within limits."""
        sl = slice(0, 6) if arm == "left" else slice(6, 12)
        q = q12.copy()
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        for _ in range(iters):
            p, R = self._tcp(q, arm)
            ep, er = p_w - p, _rotvec(R_w @ R.T)
            if np.linalg.norm(ep) < pos_tol and np.linalg.norm(er) < rot_tol:
                return q
            mujoco.mj_comPos(self.model, self.data)
            mujoco.mj_jacBody(self.model, self.data, jp, jr, self.tcp_id[arm])
            cols = self.dofadr[sl]
            J = np.vstack([jp[:, cols], 0.3 * jr[:, cols]])
            e = np.concatenate([ep, 0.3 * er])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            dq *= min(1.0, 0.3 / max(np.abs(dq).max(), 1e-9))  # at most 0.3 rad per step
            q[sl] = np.clip(q[sl] + dq, self.lo[sl], self.hi[sl])
        return None

    def ik_axis(self, q12: np.ndarray, arm: str, p_w: np.ndarray, axis: np.ndarray,
                iters: int = 200) -> np.ndarray | None:
        """Gripper point at p_w with the gripper's z axis (out of the fingers) along `axis`;
        the turn about that axis is left free (5 constraints). None if not reached."""
        sl = slice(0, 6) if arm == "left" else slice(6, 12)
        q = q12.copy()
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        for _ in range(iters):
            p, R = self._tcp(q, arm)
            ep, er = p_w - p, np.cross(R[:, 2], axis)
            if np.linalg.norm(ep) < 1e-3 and R[:, 2] @ axis > np.cos(np.radians(1.0)):
                return q
            mujoco.mj_comPos(self.model, self.data)
            mujoco.mj_jacBody(self.model, self.data, jp, jr, self.tcp_id[arm])
            cols = self.dofadr[sl]
            J = np.vstack([jp[:, cols], 0.5 * jr[:, cols]])
            e = np.concatenate([ep, 0.5 * er])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            dq *= min(1.0, 0.3 / max(np.abs(dq).max(), 1e-9))
            q[sl] = np.clip(q[sl] + dq, self.lo[sl], self.hi[sl])
        return None

    def _ik_any(self, q_seed: np.ndarray, arm: str, p_w: np.ndarray, yaw: float,
                seeds_extra: list[np.ndarray], tilts_deg=(0.0, 20.0, 35.0)) -> tuple[np.ndarray, float] | None:
        """Gripper at p_w pointing down (or, if the arm can't reach that, leaning out by up to
        35 deg towards the target), fingers turned to yaw + k*90 deg. The last wrist joint
        turns the gripper about its own axis without moving its tip, so the turn is set
        with that joint alone. Returns (joints, tilt in deg)."""
        j6 = 5 if arm == "left" else 11
        base = self.calib.model_base_offset(arm)
        out_dir = (p_w - base)[:2]
        out_dir = out_dir / max(np.linalg.norm(out_dir), 1e-9)
        for tilt in tilts_deg:
            th = np.radians(tilt)
            axis = np.array([np.sin(th) * out_dir[0], np.sin(th) * out_dir[1], -np.cos(th)])
            for seed in [q_seed, *seeds_extra]:
                q = self.ik_axis(seed, arm, p_w, axis)
                if q is None:
                    continue
                _, R = self._tcp(q, arm)
                cur = np.arctan2(R[1, 0], R[0, 0])
                # +1 on the joint turns the gripper by -1 about world z when pointing down
                deltas = sorted(((want - cur + np.pi) % (2 * np.pi) - np.pi for want in
                                 (yaw + k * np.pi / 2 for k in range(4))), key=abs)
                for d in deltas:
                    qt = q.copy()
                    qt[j6] = q[j6] - d
                    if self.lo[j6] <= qt[j6] <= self.hi[j6]:
                        return qt, tilt
        return None

    # --- collision ----------------------------------------------------------------------
    def _segments(self, q12: np.ndarray, frame_arm: str):
        return self.calib.arm_segments(list(q12), frame_arm, radius_m=LINK_R,
                                       gripper_radius_m=GRIPPER_R, camera_radius_m=CAMERA_R)

    def _check(self, q12, arm, frame_arm, table_z, obstacles, other_segs) -> dict:
        """Clearances (m, negative = collision) for one configuration."""
        segs = self._segments(q12, frame_arm)
        n = len(segs) // 2
        mine = segs[:n] if arm == "left" else segs[n:]
        out = {"table": np.inf, "objects": np.inf, "other_arm": np.inf}
        for k, (a, b, r) in enumerate(mine):
            if k == 0:  # base to shoulder: mounted on the table
                continue
            tip = k == 6  # last link ends at the gripper point
            za = a[2] - r - table_z
            zb = b[2] - (0.0 if tip else r) - table_z
            out["table"] = min(out["table"], za, zb)
            if obstacles:
                pts = a + np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 0.01) + 1))[:, None] * (b - a)
                for o in obstacles:
                    out["objects"] = min(out["objects"], float(_box_dist(pts, o).min()) - r)
            for (c, d, r2) in other_segs:
                out["other_arm"] = min(out["other_arm"], _seg_seg_dist(a, b, c, d) - r - r2)
        return out

    # --- planning -----------------------------------------------------------------------
    def plan_pick_place(self, result: dict, joints: list[float], object_id: int,
                        target_xy: list[float] | None = None, arm: str = "auto",
                        frame_arm: str | None = None) -> Plan:
        t0 = time.perf_counter()
        frame_arm = frame_arm or str(result.get("frame_id", "left_base")).split("_")[0]
        objs = result.get("objects", [])
        obj = next((o for o in objs if o["id"] == object_id), None)
        if obj is None:
            return Plan(False, arm, reasons=[f"no object with id {object_id}"])
        auto_target = target_xy is None
        if auto_target:
            fs = result.get("free_spot")
            if not fs:
                return Plan(False, arm, reasons=["no free spot on the table and no target given"])
            target_xy = fs["pos_m"][:2]
        table_z = float(result.get("table", {}).get("height_m", 0.0))
        if joints is None or len(joints) != 12:
            return Plan(False, arm, reasons=["needs the 12 current joints"])
        arms = [arm] if arm in ARMS else self._arm_order(obj, frame_arm)
        tried = []
        for a in arms:
            for tgt, note in self._targets(a, frame_arm, np.asarray(target_xy, float), obj, objs, auto_target):
                p = self._plan_arm(a, frame_arm, np.asarray(joints, float), obj, objs, table_z, tgt)
                if note:
                    p.warnings.insert(0, note)
                p.target_xy = tgt.round(4).tolist()
                tried.append(p)
                if p.feasible or not any(r.startswith("target out of reach") for r in p.reasons):
                    break
            if tried[-1].feasible:
                break
        best = next((p for p in tried if p.feasible), None)
        if best is None:  # report every arm's reasons, keep the one that got furthest
            best = max(tried, key=lambda p: len(p.q))
            best.reasons = [f"{p.arm} arm: {r}" for p in tried for r in p.reasons]
        best.ms = round((time.perf_counter() - t0) * 1e3, 1)
        return best

    def _targets(self, arm, frame_arm, target_xy, obj, objs, auto, step_m=0.03, max_m=0.25):
        """The target, then (only for the automatic free spot) points moved towards `arm`'s
        base in step_m steps that keep clear of other objects: the free spot is chosen inside
        the teleop box, which reaches further than a straight-down grasp."""
        yield target_xy, None
        if not auto:
            return
        base = self.calib.base_T_base(frame_arm, arm)[:2, 3]
        d = base - target_xy
        dist = np.linalg.norm(d)
        if dist < 1e-6:
            return
        d /= dist
        foot = 0.5 * float(max(obj["size_m"][:2]))
        others = [o for o in objs if o["id"] != obj["id"]]
        for k in range(1, int(max_m / step_m) + 1):
            xy = target_xy + d * step_m * k
            if all(np.hypot(*(np.asarray(o["pos_m"][:2]) - xy)) > foot + 0.5 * max(o["size_m"][:2]) + 0.02
                   for o in others):
                yield xy, (f"free spot out of reach for the {arm} arm: target moved "
                           f"{step_m * k * 100:.0f} cm towards it, to ({xy[0]:.2f}, {xy[1]:.2f})")

    def _arm_order(self, obj: dict, frame_arm: str) -> list[str]:
        d = {a: np.linalg.norm(self.calib.base_T_base(frame_arm, a)[:2, 3] - np.asarray(obj["pos_m"][:2])) for a in ARMS}
        return sorted(ARMS, key=d.get)

    def _plan_arm(self, arm, frame_arm, q0, obj, objs, table_z, target_xy) -> Plan:
        plan = Plan(False, arm)
        W = self._world_T_frame(arm, frame_arm)
        Wi = np.linalg.inv(W)
        R_fw = W[:3, :3]
        yaw_f = np.radians(obj["yaw_deg"])
        yaw_w = yaw_f + np.arctan2(R_fw[1, 0], R_fw[0, 0])
        h = float(obj["size_m"][2])
        grasp_z = table_z + max(h / 2, 0.012)
        place_z = table_z + max(h / 2, 0.012) + 0.005
        P = {"above_object": [*obj["pos_m"][:2], table_z + h + HOVER_M],
             "grasp": [*obj["pos_m"][:2], grasp_z],
             "above_target": [*target_xy, table_z + h + HOVER_M],
             "place": [*target_xy, place_z]}
        Pw = {k: transform(W, np.array([v]))[0] for k, v in P.items()}

        # the other arm stays where it is; obstacles: everything but the carried object,
        # minus blobs the arms themselves explain (unmasked arm parts)
        other = "right" if arm == "left" else "left"
        segs0 = self._segments(q0, frame_arm)
        n = len(segs0) // 2
        other_segs = segs0[n:] if other == "right" else segs0[:n]
        mask_segs = self.calib.arm_segments(list(q0), frame_arm)
        obstacles = []
        for o in objs:
            if o["id"] == obj["id"]:
                continue
            c = np.asarray(o["pos_m"])[None]
            from robohack.pose.scene import _segment_distance
            if any(_segment_distance(c, a, b)[0] < r for a, b, r in mask_segs):
                continue
            obstacles.append(o)

        seeds = [self.home]
        key: dict[str, np.ndarray] = {"start": q0}
        sol = self._ik_any(q0, arm, Pw["above_object"], yaw_w, seeds)
        if sol is None:
            plan.reasons.append("object out of reach: no gripper-down pose above it")
            return plan
        key["above_object"], tilt_g = sol
        Rg = self._tcp(key["above_object"], arm)[1]
        line = self._line(key["above_object"], arm, Pw["above_object"], Pw["grasp"], Rg)
        if line is None:
            plan.reasons.append("cannot lower straight down to the grasp height")
            return plan
        key["grasp"] = line[-1]
        sol = self._ik_any(key["grasp"], arm, Pw["above_target"], yaw_w, seeds)
        if sol is None:
            plan.reasons.append("target out of reach: no gripper-down pose above it")
            return plan
        key["above_target"], tilt_t = sol
        Rt = self._tcp(key["above_target"], arm)[1]
        if max(tilt_g, tilt_t) > 0:
            plan.warnings.append(f"gripper leans {max(tilt_g, tilt_t):.0f} deg from vertical "
                                 "(the target is near the edge of a straight-down reach)")
        line2 = self._line(key["above_target"], arm, Pw["above_target"], Pw["place"], Rt)
        if line2 is None:
            plan.reasons.append("cannot lower straight down to the place height")
            return plan

        # segments: (name, joint path, check objects?)
        pieces = [("to above_object", [q0, key["above_object"]], True),
                  ("lower to grasp", line, False),
                  ("lift", line[::-1], False),
                  ("carry to above_target", [line[0], key["above_target"]], True),
                  ("lower to place", line2, False),
                  ("retreat", line2[::-1], False)]
        t, qs, phase = [0.0], [q0], []
        plan.waypoints.append({"name": "start", "t": 0.0, "q": q0.round(4).tolist()})
        for name, path, _ in pieces:
            for qa, qb in zip(path[:-1], path[1:]):
                d = float(np.abs(qb - qa).max())
                if d < 1e-6:
                    continue
                T = max(1.875 * d / self.vmax, 0.2)  # quintic peak speed = 1.875 * d / T
                n_s = max(1, int(np.ceil(d / (0.5 * self.max_step))))
                for i in range(1, n_s + 1):
                    s = i / n_s
                    s5 = 10 * s**3 - 15 * s**4 + 6 * s**5
                    qs.append(qa + s5 * (qb - qa))
                    t.append(t[-1] + T / n_s)
                    phase.append(name)
            plan.waypoints.append({"name": name.split(" ", 1)[-1].replace("to ", ""), "t": round(t[-1], 2),
                                   "q": path[-1].round(4).tolist()})

        # checks at every sample
        clear = {"table": np.inf, "objects": np.inf, "other_arm": np.inf}
        box = self.calib.workspace_in_base(arm)
        outside = 0
        tcp_f = []
        for i, q in enumerate(qs):
            ph = phase[i - 1] if i else "start"
            near = ph in ("lower to grasp", "lift", "lower to place", "retreat")
            c = self._check(q, arm, frame_arm, table_z, [] if near else obstacles, other_segs)
            for k in clear:
                clear[k] = min(clear[k], c[k])
            p, _ = self._tcp(q, arm)
            tcp_f.append(transform(Wi, p[None])[0])
            p_own = p - self.calib.model_base_offset(arm)
            if ((p_own < box[:, 0]) | (p_own > box[:, 1])).any():
                outside += 1
        plan.min_clearance_m = {k: round(float(v), 4) if np.isfinite(v) else None for k, v in clear.items()}
        if clear["table"] < TABLE_MARGIN_M:
            plan.reasons.append(f"an arm link comes within {clear['table'] * 1000:.0f} mm of the table")
        if clear["objects"] < OBJECT_MARGIN_M:
            plan.reasons.append(f"passes {clear['objects'] * 1000:.0f} mm from another object")
        if clear["other_arm"] < 0.02:
            plan.reasons.append(f"comes within {clear['other_arm'] * 1000:.0f} mm of the other arm")
        if len(qs) > self.max_waypoints:
            plan.warnings.append(f"{len(qs)} samples: more than the station's {self.max_waypoints}-waypoint limit "
                                 "(it would need to be sent in parts)")
        if outside:
            plan.warnings.append(f"{outside} of {len(qs)} samples are outside the teleop guard's workspace box "
                                 f"(it keeps the gripper {self.fk.safety['workspace_m']['minimum_table_clearance'] * 100:.0f} cm "
                                 f"above its table at z={self.fk.safety['table_z_m']} m); the guard would refuse them")
        model_table = self.fk.safety["table_z_m"]
        if abs(table_z - model_table) > 0.05 and frame_arm == arm:
            plan.warnings.append(f"cameras see the table at z={table_z:.2f} m but the robot model/safety file "
                                 f"say {model_table:.2f} m: check the calibration before trusting heights")
        plan.feasible = not plan.reasons
        stride = max(1, len(qs) // 300)
        plan.t = [round(x, 3) for x in t[::stride]]
        plan.q = [x.round(4).tolist() for x in qs[::stride]]
        plan.tcp = [x.round(4).tolist() for x in tcp_f[::stride]]
        for i in np.linspace(0, len(qs) - 1, min(len(qs), 40)).astype(int):
            segs = self._segments(qs[i], frame_arm)
            mine = segs[:n] if arm == "left" else segs[n:]
            plan.arm_chains.append({"t": round(t[i], 3),
                                    "points": [mine[0][0].round(4).tolist()] + [s[1].round(4).tolist() for s in mine[:7]]})
        return plan

    def _line(self, q_start, arm, p_from, p_to, R, step=LINE_STEP_M) -> list[np.ndarray] | None:
        """Joint configurations moving the gripper in a straight line, IK every `step` m."""
        n = max(1, int(np.ceil(np.linalg.norm(p_to - p_from) / step)))
        out, q = [q_start], q_start
        for i in range(1, n + 1):
            q = self.ik(q, arm, p_from + (p_to - p_from) * i / n, R)
            if q is None:
                return None
            out.append(q)
        return out

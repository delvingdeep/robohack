"""Simulated YAM station with the same command interface as the real one.

Commands are 12 arm joints (left 1-6, right 1-6, the operator console's order and
calibration) plus a gripper opening per arm in [0, 1] (1 = open, as in poses.json).
Each `step()` advances one 100 ms control period, the station's command rate.

    sim = StationSim()
    q = sim.ik("right", pos=[0.35, -0.2, -0.05], down=True)
    sim.move_to(q)               # interpolated, at most 0.06 rad per joint per step
    sim.set_gripper("right", 0.0)
    sim.step(5)
    rgb = sim.render("top")

The step clamp mirrors the station guard's max_adjacent_delta_rad so a trajectory
that runs here is not refused there; the guard's other checks (workspace box,
table clearance, collisions) belong in the safety filter, not here.
"""

from __future__ import annotations

import json

import mujoco
import numpy as np

from robohack.sim.camera import relay_look
from robohack.sim.scene import ARMS, GRIPPER_STROKE, STATION, arm_qpos_adr, build_model

SAFETY = json.loads((STATION / "safety.json").read_text())
CONTROL_DT = 0.1
MAX_STEP_RAD = SAFETY["max_adjacent_delta_rad"]  # 0.06 rad per 100 ms


class StationSim:
    def __init__(self, model: mujoco.MjModel | None = None, key: str = "home", seed: int | None = None):
        self.model = model or build_model()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.qadr = np.array(arm_qpos_adr(m))
        self.arm_act = np.array([m.actuator(f"{a}_joint{i}").id for a in ARMS for i in range(1, 7)])
        self.grip_act = {a: m.actuator(f"{a}_gripper").id for a in ARMS}
        self.grip_qadr = {a: [m.jnt_qposadr[m.joint(f"{a}_joint{j}").id] for j in (7, 8)] for a in ARMS}
        self.dof = {a: np.array([m.jnt_dofadr[m.joint(f"{a}_joint{i}").id] for i in range(1, 7)]) for a in ARMS}
        self.lo = m.jnt_range[[m.joint(f"{a}_joint{i}").id for a in ARMS for i in range(1, 7)], 0]
        self.hi = m.jnt_range[[m.joint(f"{a}_joint{i}").id for a in ARMS for i in range(1, 7)], 1]
        self.substeps = round(CONTROL_DT / m.opt.timestep)
        self._renderers: dict[tuple, mujoco.Renderer] = {}
        self.rng = np.random.default_rng(seed)
        self.wall_t0 = 13 * 3600 + 33 * 60  # clock shown in the stamp, seconds after midnight
        self._frame = 0
        self.image_settings: dict = {}  # relay_look overrides; set by randomize.randomize()
        self.reset(key)

    # ---- state -----------------------------------------------------------------
    def reset(self, key: str = "home") -> None:
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key(key).id)
        mujoco.mj_forward(self.model, self.data)

    @property
    def time(self) -> float:
        return float(self.data.time)

    @property
    def joints(self) -> np.ndarray:
        return self.data.qpos[self.qadr].copy()

    @property
    def joint_targets(self) -> np.ndarray:
        return self.data.ctrl[self.arm_act].copy()

    def gripper(self, arm: str) -> float:
        """Measured opening in [0, 1]: the mean of the two fingers (they are coupled, not rigidly)."""
        return float(np.mean(self.data.qpos[self.grip_qadr[arm]]) / GRIPPER_STROKE)

    def ee_pose(self, arm: str) -> tuple[np.ndarray, np.ndarray]:
        """Position and rotation of the `<arm>_grasp` TCP (robohack.kin.fk's frame)."""
        body = self.data.body(f"{arm}_grasp")
        return body.xpos.copy(), body.xmat.reshape(3, 3).copy()

    def object_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        body = self.data.body(name)
        return body.xpos.copy(), body.xquat.copy()

    def contacts(self) -> list[tuple[str, str]]:
        m, d = self.model, self.data
        return [(m.geom(c.geom1).name or m.body(m.geom_bodyid[c.geom1]).name,
                 m.geom(c.geom2).name or m.body(m.geom_bodyid[c.geom2]).name) for c in d.contact[:d.ncon]]

    # ---- commands --------------------------------------------------------------
    def set_joints(self, q: np.ndarray) -> np.ndarray:
        """Set the 12 joint targets, clamped to joint limits and to MAX_STEP_RAD from the current target."""
        q = np.clip(np.asarray(q, float), self.lo, self.hi)
        cur = self.joint_targets
        q = cur + np.clip(q - cur, -MAX_STEP_RAD, MAX_STEP_RAD)
        self.data.ctrl[self.arm_act] = q
        return q

    def set_gripper(self, arm: str, opening: float) -> None:
        self.data.ctrl[self.grip_act[arm]] = float(np.clip(opening, 0, 1)) * GRIPPER_STROKE

    def step(self, n: int = 1) -> None:
        """Advance n control periods of 100 ms."""
        mujoco.mj_step(self.model, self.data, nstep=self.substeps * n)

    def move_to(self, q: np.ndarray, settle_steps: int = 3) -> int:
        """Drive the joint targets to q at the guard's step limit, then let the arms settle."""
        q = np.clip(np.asarray(q, float), self.lo, self.hi)
        n = 0
        while np.max(np.abs(q - self.joint_targets)) > 1e-6:
            self.set_joints(q)
            self.step()
            n += 1
        self.step(settle_steps)
        return n + settle_steps

    def move_linear(self, arm: str, pos, speed: float = 0.1, settle_steps: int = 3, **orient) -> int:
        """Move one arm's TCP along a straight line to pos at `speed` m/s, solving IK every period.

        Orientation is held fixed: pass rot= or down=True, yaw= as for ik(); otherwise the current
        TCP rotation is kept. Returns the number of control periods used.
        """
        start, rot = self.ee_pose(arm)
        if not orient:
            orient = dict(rot=rot)
        pos = np.asarray(pos, float)
        n = max(1, int(np.ceil(np.linalg.norm(pos - start) / (speed * CONTROL_DT))))
        q = self.joint_targets
        for i in range(1, n + 1):
            q = self.ik(arm, start + (pos - start) * i / n, q0=q, **orient)
            self.set_joints(q)
            self.step()
        return n + self.move_to(q, settle_steps)

    # ---- kinematics ------------------------------------------------------------
    def ik(self, arm: str, pos, rot: np.ndarray | None = None, down: bool = False, yaw: float = 0.0,
           q0: np.ndarray | None = None, iters: int = 200, tol: float = 1e-4) -> np.ndarray:
        """Damped least-squares IK for one arm's TCP; returns all 12 joints (the other arm unchanged).

        rot: desired TCP rotation. down=True asks for a top-down grasp (approach axis -z) with
        the jaws closing along heading `yaw` in the table plane.
        """
        if down:
            close = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            z = np.array([0.0, 0.0, -1.0])
            rot = np.column_stack([np.cross(close, z), close, z])
        m = self.model
        d = mujoco.MjData(m)
        d.qpos[:] = self.data.qpos
        q = self.joint_targets if q0 is None else np.asarray(q0, float).copy()
        k = 0 if arm == "left" else 6
        d.qpos[self.qadr] = q
        bid = m.body(f"{arm}_grasp").id
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            err = np.asarray(pos, float) - d.xpos[bid]
            if rot is not None:
                R = d.xmat[bid].reshape(3, 3)
                err_r = 0.5 * sum(np.cross(R[:, i], rot[:, i]) for i in range(3))
                err = np.concatenate([err, 0.5 * err_r])
            if np.linalg.norm(err) < tol:
                break
            mujoco.mj_jacBody(m, d, jacp, jacr, bid)
            J = jacp[:, self.dof[arm]] if rot is None else np.vstack([jacp, 0.5 * jacr])[:, self.dof[arm]]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(J.shape[0]), err)
            q[k:k + 6] = np.clip(q[k:k + 6] + dq, self.lo[k:k + 6], self.hi[k:k + 6])
            d.qpos[self.qadr] = q
        return q

    # ---- cameras ---------------------------------------------------------------
    def _renderer(self, width: int, height: int, depth: bool = False) -> mujoco.Renderer:
        key = (width, height, depth)
        r = self._renderers.get(key)
        if r is None:
            r = self._renderers[key] = mujoco.Renderer(self.model, height, width)
            if depth:
                r.enable_depth_rendering()
        return r

    def render(self, camera: str = "top", width: int = 640, height: int = 360, realistic: bool = False,
               stamp: bool = True) -> np.ndarray:
        """RGB frame from a sim camera (top, left_wrist, right_wrist).

        realistic=True passes it through camera.relay_look(): sensor noise, lens blur, the relay's
        timestamp box and MJPEG compression, so it looks like the real relay frame.
        """
        r = self._renderer(width, height)
        r.update_scene(self.data, camera)
        rgb = r.render()
        if realistic:
            self._frame += 1
            rgb = relay_look(rgb, self.rng, stamp=stamp, t=self.wall_t0 + self.time, frame=self._frame,
                             **self.image_settings)
        return rgb

    def render_depth(self, camera: str = "top", width: int = 640, height: int = 360) -> np.ndarray:
        """Metric depth (m) along each pixel's optical axis, like the RealSense depth stream."""
        r = self._renderer(width, height, depth=True)
        r.update_scene(self.data, camera)
        return r.render()

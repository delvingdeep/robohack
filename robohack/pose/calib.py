"""Where each camera is, in each arm's base frame.

Frames
------
* arm base (`left_base` / `right_base`): the frame the station's camera calibration was
  solved in. Same orientation as the model world, origin at that arm's base on z=0.
  Poses are reported here because it does not depend on the arm spacing.
* model world (`yam_bimanual/base_link` in model.xml): arm bases at y = +/-0.35.
  Note: the October 15 camera calibration was solved with a 0.5 m base spacing
  (`calibration_base_spacing_m`), so only per-arm-base numbers come straight from it.

Top camera:   T_base_cam = overhead_T_<arm>_base_cam.npy
Wrist camera: T_base_cam = T_base_grasp(joints, via FK) @ T_grasp_camera
"""

from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "station"
ARMS = ("left", "right")


class StationCalib:
    def __init__(self, assets: Path = ASSETS):
        self.assets = assets
        self.top = {a: np.load(assets / f"overhead_T_{a}_base_cam.npy") for a in ARMS}
        wrist = json.loads((assets / "wrist_cameras.json").read_text())
        self.wrist_meta = {k: v for k, v in wrist.items() if k != "wrist"}
        self.grasp_T_cam = {a: np.array(wrist["wrist"][a]["T_grasp_camera"]) for a in ARMS}
        for T in (*self.top.values(), *self.grasp_T_cam.values()):
            R = T[:3, :3]
            if T.shape != (4, 4) or not np.allclose(R @ R.T, np.eye(3), atol=1e-4):
                raise ValueError("calibration transform is not a rigid 4x4")

    @cached_property
    def _fk(self):
        from robohack.kin.fk import StationFK  # mujoco model: arm bases, FK, workspace boxes
        return StationFK(self.assets)

    def model_base_offset(self, arm: str) -> np.ndarray:
        """Arm base origin in the model world (z=0 under link1)."""
        p = self._fk.model.body(f"{arm}_link1").pos
        return np.array([p[0], p[1], 0.0])

    def workspace_in_base(self, arm: str) -> np.ndarray:
        """The teleop guard's Cartesian box for `arm`, [[xlo,xhi],[ylo,yhi],[zlo,zhi]], in its base frame."""
        return self._fk.workspace_boxes[arm] - self.model_base_offset(arm)[:, None]

    def base_T_base(self, to_arm: str, from_arm: str) -> np.ndarray:
        """Pose of `from_arm`'s base in `to_arm`'s base frame, from the camera calibration
        itself (so it uses the spacing the calibration was solved with, not model.xml's)."""
        return self.top[to_arm] @ np.linalg.inv(self.top[from_arm])

    def arm_segments(self, joints: list[float], frame_arm: str, radius_m: float = 0.09,
                     gripper_radius_m: float = 0.10, camera_radius_m: float = 0.08
                     ) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Both arms as capsules (a, b, radius) in `frame_arm`'s base frame, for masking.

        Radii cover the links (YAM motors are ~7 cm across) plus ~2 cm of calibration error;
        checked against live top-camera depth (2026-12-13: leftover arm points sat 7-15 cm
        from the link axes with the earlier 6-7 cm radii). Each wrist camera and its mount,
        which stick out of the gripper, get their own capsule from the gripper to the camera.
        """
        _grasp_matrices(self._fk, joints)  # runs FK into self._fk.data
        segs = []
        for arm in ARMS:
            names = [f"{arm}_link{i}" for i in range(1, 7)] + [f"{arm}_grasp"]
            pts = np.array([self._fk.data.body(n).xpos for n in names]) - self.model_base_offset(arm)
            pts = transform(self.base_T_base(frame_arm, arm), pts)
            base = transform(self.base_T_base(frame_arm, arm), np.zeros((1, 3)))[0]
            chain = np.vstack([base, pts])
            for k in range(len(chain) - 1):
                r = gripper_radius_m if k >= len(chain) - 3 else radius_m
                segs.append((chain[k], chain[k + 1], r))
            if arm in self.grasp_T_cam:
                cam = self.base_T_camera(arm, frame_arm, joints)
                c = cam[:3, 3]
                segs.append((chain[-2], c, camera_radius_m))               # mount: wrist to camera
                segs.append((c, c - 0.03 * cam[:3, 2], camera_radius_m))   # camera body behind the lens
        return segs

    def base_T_camera(self, camera: str, arm: str, joints: list[float] | None = None) -> np.ndarray:
        """4x4 pose of `camera` ('top', 'left', 'right') in `arm`'s base frame.

        Wrist cameras: FK of their own arm x T_grasp_camera, then moved into `arm`'s frame
        with the calibration's base-to-base transform. Needs the 12 current joints.
        """
        if camera == "top":
            return self.top[arm]
        if camera not in ARMS:
            raise ValueError(f"unknown camera {camera}")
        if joints is None:
            raise ValueError("wrist camera pose needs the 12 current joints")
        T_world_grasp = _grasp_matrices(self._fk, joints)[camera]
        T_own_world = np.eye(4)
        T_own_world[:3, 3] = -self.model_base_offset(camera)
        return self.base_T_base(arm, camera) @ T_own_world @ T_world_grasp @ self.grasp_T_cam[camera]


def _grasp_matrices(fk, joints: list[float]) -> dict[str, np.ndarray]:
    import mujoco

    if len(joints) != 12:
        raise ValueError(f"expected 12 joints, got {len(joints)}")
    fk.data.qpos[:] = 0
    fk.data.qpos[fk.qadr] = joints
    mujoco.mj_kinematics(fk.model, fk.data)
    out = {}
    for arm in ARMS:
        body = fk.data.body(fk.tcp[arm])
        T = np.eye(4)
        T[:3, :3] = body.xmat.reshape(3, 3)
        T[:3, 3] = body.xpos
        out[arm] = T
    return out


def transform(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]

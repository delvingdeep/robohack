"""Forward kinematics for the bimanual YAM station, matching its safety layer.

Uses the station's calibrated MuJoCo model (assets/station/model.xml, copied from
blupe-evals/config/yam_calibration/native-both-overhead-20261015). The 12 joints
the operator console reports go straight into qpos: the model's joint ranges are
already shifted by the native calibration, so no joint arithmetic is needed.

Frame: "yam_bimanual/base_link" (the model world). +x forward, +y left, +z up;
the left arm base is at y=+0.35, the right at y=-0.35.
"""

from __future__ import annotations

import json
import re
from functools import cached_property
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parent.parent / "assets" / "station"
ARMS = ("left", "right")


def _load_model_without_meshes(model_xml: Path) -> mujoco.MjModel:
    # Visual meshes are not shipped with the model and do not affect kinematics.
    xml = model_xml.read_text()
    xml = re.sub(r"<mesh\b[^>]*/>", "", xml)
    xml = re.sub(r"<geom\b[^>]*type=\"mesh\"[^>]*/>", "", xml)
    xml = re.sub(r"meshdir=\"[^\"]*\"", "", xml)
    return mujoco.MjModel.from_xml_string(xml)


def rpy_from_matrix(R: np.ndarray) -> tuple[float, float, float]:
    """Roll, pitch, yaw (rad), R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    pitch = float(np.arcsin(-np.clip(R[2, 0], -1, 1)))
    roll = float(np.arctan2(R[2, 1], R[2, 2]))
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    return roll, pitch, yaw


class StationFK:
    def __init__(self, assets: Path = ASSETS):
        self.model = _load_model_without_meshes(assets / "model.xml")
        self.data = mujoco.MjData(self.model)
        self.safety = json.loads((assets / "safety.json").read_text())
        self.tcp = self.safety["tcp_links"]
        self.qadr = [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{a}_joint{i}")]
                     for a in ARMS for i in range(1, 7)]

    @cached_property
    def workspace_boxes(self) -> dict[str, np.ndarray]:
        """Per-arm Cartesian box [[xlo,xhi],[ylo,yhi],[zlo,zhi]], as the station's teleop guard builds it."""
        s, w = self.safety, self.safety["workspace_m"]
        boxes = {}
        for arm in ARMS:
            x, y, z = s["rest_tip_m"][arm]
            ys = [y - w["inward"], y + w["outward"]] if arm == "left" else [y - w["outward"], y + w["inward"]]
            zlo = max(z - w["down"], s["table_z_m"] + w["minimum_table_clearance"])
            boxes[arm] = np.array([[x - w["backward"], x + w["forward"]], ys, [zlo, z + w["up"]]])
        return boxes

    def ee_poses(self, joints: list[float]) -> dict[str, dict]:
        """End-effector pose of each arm for the 12 reported joints (left 6, right 6)."""
        if len(joints) != 12:
            raise ValueError(f"expected 12 joints, got {len(joints)}")
        self.data.qpos[:] = 0
        self.data.qpos[self.qadr] = joints
        mujoco.mj_kinematics(self.model, self.data)
        out = {}
        for arm in ARMS:
            body = self.data.body(self.tcp[arm])
            p, R = body.xpos.copy(), body.xmat.reshape(3, 3).copy()
            box = self.workspace_boxes[arm]
            margin = np.minimum(p - box[:, 0], box[:, 1] - p)  # >0 inside, per axis
            approach = R[:, 2]  # gripper z axis (points out of the fingers)
            out[arm] = {
                "pos_m": p.round(4).tolist(),
                "rpy_rad": [round(v, 4) for v in rpy_from_matrix(R)],
                "quat_wxyz": body.xquat.round(4).tolist(),
                "approach": approach.round(3).tolist(),
                "tilt_from_down_deg": round(float(np.degrees(np.arccos(np.clip(-approach[2], -1, 1)))), 1),
                "workspace_margin_m": margin.round(4).tolist(),
                "inside_workspace": bool((margin >= 0).all()),
                "height_above_table_m": round(float(p[2] - self.safety["table_z_m"]), 4),
            }
        return out


if __name__ == "__main__":
    fk = StationFK()
    park = json.loads((ASSETS / "poses.json").read_text())["park_pose"]
    poses = fk.ee_poses(park)
    for arm in ARMS:
        print(arm, poses[arm]["pos_m"], "rest_tip", fk.safety["rest_tip_m"][arm])

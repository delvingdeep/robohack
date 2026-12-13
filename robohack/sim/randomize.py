"""Domain randomization around the calibrated scene, for policies that must transfer to the robot.

    sim = StationSim(seed=0)
    for episode in range(n):
        sim.reset()
        params = randomize(sim, rng)       # always relative to the calibrated values
        ... run the episode; sim.render(cam, realistic=True) applies the sampled image settings

Every call starts from the nominal (calibrated) model, so randomizations never accumulate;
`restore(sim)` puts the nominal values back. Ranges in `DR` are deliberately moderate:
the calibration already matches the real frame, so they only need to cover what it
cannot (time of day, auto-exposure, small camera bumps, objects placed by hand).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from robohack.sim.layout import OBJECTS


@dataclass
class DR:
    # lighting / exposure
    light_scale: tuple[float, float] = (0.75, 1.3)     # all lights and ambient together (exposure)
    light_dir_jitter: float = 0.25                      # added to each light direction (unit vector)
    light_pos_jitter: float = 0.3                       # m
    white_balance: float = 0.04                         # per-channel gain std
    # appearance
    color_jitter: float = 0.03                          # relative per-channel std, per colour group
    # cameras
    cam_pos_jitter: dict[str, float] = field(default_factory=lambda: {"top": 0.01, "left_wrist": 0.004, "right_wrist": 0.004})
    cam_rot_jitter_deg: dict[str, float] = field(default_factory=lambda: {"top": 1.0, "left_wrist": 2.0, "right_wrist": 2.0})
    fovy_jitter_deg: float = 0.8
    # image pipeline (camera.relay_look)
    noise: tuple[float, float] = (1.5, 4.0)
    blur: tuple[float, float] = (0.3, 0.9)
    jpeg_quality: tuple[int, int] = (65, 92)
    # scene
    object_xy_jitter: float = 0.02                      # m
    object_yaw_jitter: float = 0.3                      # rad
    # physics
    friction_scale: tuple[float, float] = (0.7, 1.3)
    mass_scale: tuple[float, float] = (0.8, 1.25)
    actuator_gain_scale: tuple[float, float] = (0.85, 1.15)
    joint_damping_scale: tuple[float, float] = (0.7, 1.5)


_FIELDS = ("light_diffuse", "light_specular", "light_dir", "light_pos", "geom_rgba", "cam_pos", "cam_quat",
           "cam_fovy", "geom_friction", "body_mass", "body_inertia", "actuator_gainprm", "actuator_biasprm",
           "dof_damping")


def _nominal(sim) -> dict:
    if not hasattr(sim, "_dr_nominal"):
        m = sim.model
        sim._dr_nominal = {f: getattr(m, f).copy() for f in _FIELDS}
        sim._dr_nominal["ambient"] = m.vis.headlight.ambient.copy()
        sim._dr_nominal["headlight"] = m.vis.headlight.diffuse.copy()
    return sim._dr_nominal


def restore(sim) -> None:
    """Put back the calibrated model values and the default image pipeline."""
    nom = _nominal(sim)
    m = sim.model
    for f in _FIELDS:
        getattr(m, f)[:] = nom[f]
    m.vis.headlight.ambient[:] = nom["ambient"]
    m.vis.headlight.diffuse[:] = nom["headlight"]
    sim.image_settings = {}


def _object_bodies(m: mujoco.MjModel) -> list[int]:
    return [m.body(name).id for name in OBJECTS]


def randomize(sim, rng: np.random.Generator, dr: DR = DR(), objects: bool = True) -> dict:
    """Sample one randomization of the scene; returns what was applied, for logging."""
    restore(sim)
    nom = _nominal(sim)
    m, d = sim.model, sim.data
    u = rng.uniform
    out: dict = {}

    # Lighting and exposure.
    k = u(*dr.light_scale)
    m.light_diffuse[:] = nom["light_diffuse"] * k
    m.light_specular[:] = nom["light_specular"] * k
    m.vis.headlight.ambient[:] = nom["ambient"] * k
    m.vis.headlight.diffuse[:] = nom["headlight"] * k
    dirs = nom["light_dir"] + rng.normal(0, dr.light_dir_jitter, nom["light_dir"].shape)
    m.light_dir[:] = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    m.light_pos[:] = nom["light_pos"] + rng.normal(0, dr.light_pos_jitter, nom["light_pos"].shape)
    out["exposure"] = round(k, 3)

    # Colours: one multiplier per distinct nominal colour, so each object stays one colour.
    rgba = nom["geom_rgba"]
    keys, inverse = np.unique(np.round(rgba, 5), axis=0, return_inverse=True)
    mult = 1 + rng.normal(0, dr.color_jitter, (len(keys), 3))
    m.geom_rgba[:, :3] = np.clip(rgba[:, :3] * mult[inverse.ravel()], 0, 1)

    # Cameras: small bumps in pose and field of view.
    for name, sigma in dr.cam_pos_jitter.items():
        cid = m.camera(name).id
        m.cam_pos[cid] = nom["cam_pos"][cid] + rng.normal(0, sigma, 3)
        axis = rng.normal(size=3)
        dq = np.zeros(4)
        mujoco.mju_axisAngle2Quat(dq, axis / np.linalg.norm(axis), np.deg2rad(rng.normal(0, dr.cam_rot_jitter_deg[name])))
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, nom["cam_quat"][cid], dq)
        m.cam_quat[cid] = q
        m.cam_fovy[cid] = nom["cam_fovy"][cid] + rng.normal(0, dr.fovy_jitter_deg)

    # Image pipeline, applied by StationSim.render(realistic=True).
    sim.image_settings = dict(
        noise=u(*dr.noise), blur=u(*dr.blur), jpeg_quality=int(rng.integers(*dr.jpeg_quality, endpoint=True)),
        gain=tuple(float(x) for x in 1 + rng.normal(0, dr.white_balance, 3)),
    )
    out["image"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in sim.image_settings.items()}

    # Physics of the loose objects and the arms.
    bodies = _object_bodies(m)
    for b in bodies:
        s = u(*dr.mass_scale)
        m.body_mass[b] = nom["body_mass"][b] * s
        m.body_inertia[b] = nom["body_inertia"][b] * s
        for g in np.where(m.geom_bodyid == b)[0]:
            m.geom_friction[g, 0] = nom["geom_friction"][g, 0] * u(*dr.friction_scale)
    arm_acts = [i for i in range(m.nu) if "_joint" in m.actuator(i).name]
    g = u(*dr.actuator_gain_scale, size=len(arm_acts))
    m.actuator_gainprm[arm_acts, 0] = nom["actuator_gainprm"][arm_acts, 0] * g
    m.actuator_biasprm[arm_acts, 1] = nom["actuator_biasprm"][arm_acts, 1] * g
    m.dof_damping[:] = nom["dof_damping"] * u(*dr.joint_damping_scale)

    # Object placement: jitter around the recorded layout.
    if objects:
        for name in OBJECTS:
            jid = m.joint(f"{name}_free").id
            a = m.jnt_qposadr[jid]
            d.qpos[a:a + 2] += rng.normal(0, dr.object_xy_jitter, 2)
            dq = np.zeros(4)
            mujoco.mju_axisAngle2Quat(dq, np.array([0, 0, 1.0]), rng.normal(0, dr.object_yaw_jitter))
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, dq, d.qpos[a + 3:a + 7])
            d.qpos[a + 3:a + 7] = q
            d.qvel[m.jnt_dofadr[jid]:m.jnt_dofadr[jid] + 6] = 0
        mujoco.mj_forward(m, d)
    return out

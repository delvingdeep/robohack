"""MuJoCo twin of the bimanual YAM station: the calibrated arms plus the known table scene.

The arms come from the station's calibrated model (assets/station/model-linear-4310-*.xml),
loaded unmodified so joint conventions, limits and the grasp TCP match the real robot and
robohack.kin.fk exactly. On top of it this module adds, in code:

* i2rt's linear_4310 gripper with sliding fingers, mounted so the station TCP
  (`<arm>_grasp`) stays where the safety layer expects it, plus a position actuator.
* Collision: arm links, gripper and finger pads collide with the table and objects
  (not with each other or the other arm; keep that in the safety filter).
* Gravity compensation on the arms, as the real controller does.
* The table, the arm rail, the tray and the loose objects of the known scene
  (layout.py), and the overhead and wrist cameras.

Frame: yam_bimanual/base_link. +x forward, +y left, +z up, table top at z = -0.16.
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

from robohack.sim import layout as L
from robohack.sim import textures
from robohack.sim.fetch_meshes import MESH_DIR, missing

ASSETS = Path(__file__).resolve().parent.parent / "assets"
STATION = ASSETS / "station"
ARM_XML = STATION / "model-linear-4310-20261204.xml"
GRIPPER_XML = MESH_DIR / "linear_4310" / "linear_4310.xml"
ARMS = ("left", "right")

TABLE_Z = json.loads((STATION / "safety.json").read_text())["table_z_m"]
GRIPPER_STROKE = 0.0475  # m per finger; 0 = closed (i2rt linear_4310 joint7 range)

# Where i2rt's grasp_site (the fingertip centre) goes in the station grasp frame: 12 mm beyond
# the station TCP along the approach axis, turned 90 deg about it so i2rt x (the jaw stroke)
# is station y. That puts i2rt's gripper body where the station's own palm mesh sits.
GRASP_SITE_IN_TCP = ([0.0, 0.0, 0.012], [np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
# Finger pad boxes in each tip body's frame: the last 34 mm of the tip, 10 x 40 mm.
# The tip meshes are L-shaped, so their convex hulls would fill the jaw gap.
PAD = {
    "tip_left": ([-0.07312, 0.02399, -0.04954], [0.01704, 0.02004, 0.005]),
    "tip_right": ([-0.02399, -0.07312, -0.04954], [0.02004, 0.01704, 0.005]),
}

# Collision bits: scene (table, objects) = 1, robot = 2. Robot collides with scene only.
SCENE_BITS = dict(contype=1, conaffinity=1)
ROBOT_BITS = dict(contype=2, conaffinity=1)

BOX = mujoco.mjtGeom.mjGEOM_BOX
CYL = mujoco.mjtGeom.mjGEOM_CYLINDER
CAPSULE = mujoco.mjtGeom.mjGEOM_CAPSULE
SPHERE = mujoco.mjtGeom.mjGEOM_SPHERE
ELLIPSOID = mujoco.mjtGeom.mjGEOM_ELLIPSOID


def _require_meshes() -> None:
    if missing():
        raise FileNotFoundError(
            f"YAM meshes missing from {MESH_DIR}: {', '.join(missing())}. "
            "Run: uv run python -m robohack.sim.fetch_meshes"
        )


def _compose(a: tuple, b: tuple) -> tuple[np.ndarray, np.ndarray]:
    pos, quat = np.zeros(3), np.zeros(4)
    mujoco.mju_mulPose(pos, quat, np.asarray(a[0], float), np.asarray(a[1], float),
                       np.asarray(b[0], float), np.asarray(b[1], float))
    return pos, quat


def _inverse(a: tuple) -> tuple[np.ndarray, np.ndarray]:
    pos, quat = np.zeros(3), np.zeros(4)
    mujoco.mju_negPose(pos, quat, np.asarray(a[0], float), np.asarray(a[1], float))
    return pos, quat


def _gripper_mount(child: mujoco.MjSpec) -> dict:
    """Attachment frame F with F * root_pose * site_pose = GRASP_SITE_IN_TCP.

    attach_body keeps the child root's own pose, so it has to be undone along with the site's.
    """
    root, site = child.body("gripper"), child.site("grasp_site")
    f = _compose(_compose(GRASP_SITE_IN_TCP, _inverse((site.pos, site.quat))), _inverse((root.pos, root.quat)))
    return dict(pos=f[0].tolist(), quat=f[1].tolist())


def _robot_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(ARM_XML))
    spec.meshdir = str(MESH_DIR)
    spec.modelname = "yam_station_sim"
    spec.option.timestep = 0.002
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10  # firmer frictional grasps
    for key in list(spec.keys):
        spec.delete(key)  # rebuilt for the full state in build_spec()

    for arm in ARMS:
        grasp = spec.body(f"{arm}_grasp")
        for name in ("ee_palm", "ee_finger_a", "ee_finger_b"):
            spec.delete(spec.geom(f"{arm}_{name}"))  # static placeholders

        child = mujoco.MjSpec.from_file(str(GRIPPER_XML))
        child.meshdir = str(GRIPPER_XML.parent / "assets")
        frame = grasp.add_frame(**_gripper_mount(child))
        frame.attach_body(child.body("gripper"), f"{arm}_", "")

        for tip, (pos, half) in PAD.items():
            spec.body(f"{arm}_{tip}").add_geom(
                name=f"{arm}_{tip}_pad", type=BOX, pos=pos, size=half, rgba=[0.1, 0.1, 0.1, 1],
                group=3, condim=4, friction=[1.5, 0.02, 0.002], priority=1,
                solref=[0.004, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2], **ROBOT_BITS,
            )
        for site in (f"{arm}_grasp_site", f"{arm}_tcp_site"):
            spec.site(site).group = 4  # i2rt's markers; hidden in renders
        grasp.add_site(name=f"{arm}_tcp", size=[0.006, 0, 0], rgba=[0, 1, 0, 0.6], group=4)

        act = spec.add_actuator(name=f"{arm}_gripper", target=f"{arm}_joint7")
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0] = 400
        act.biasprm[:3] = [0, -400, -20]
        act.ctrlrange = [0, GRIPPER_STROKE]
        act.ctrllimited = True
        act.forcerange = [-40, 40]
        act.forcelimited = True

    # Arm and gripper bodies: gravity-compensated and solid against the scene.
    for body in spec.bodies:
        if body.name.startswith(ARMS):
            body.gravcomp = 1
    for geom in spec.geoms:
        body = geom.parent
        on_robot = body.name.startswith(ARMS) or (geom.type == mujoco.mjtGeom.mjGEOM_MESH and body.name == "world")
        if on_robot and not geom.name.endswith("_pad"):
            geom.rgba = L.ROBOT_RGBA
            geom.material = "robot"
            if geom.type == mujoco.mjtGeom.mjGEOM_MESH and "tip" not in body.name:
                geom.contype, geom.conaffinity = ROBOT_BITS["contype"], ROBOT_BITS["conaffinity"]
            else:
                geom.contype = geom.conaffinity = 0  # finger meshes: visual only, pads collide
    return spec


def _add_look(spec: mujoco.MjSpec) -> None:
    """Materials, lights and room, tuned so renders match the real cameras (see layout.py)."""
    tex = textures.ensure()
    vis = spec.visual
    vis.headlight.ambient = L.LIGHTING["ambient"]
    vis.headlight.diffuse = L.LIGHTING["headlight"]
    vis.headlight.specular = [0, 0, 0]
    vis.quality.shadowsize = 4096
    vis.quality.offsamples = 8
    vis.map.znear = 0.005
    vis.global_.offwidth = 1280
    vis.global_.offheight = 720
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                     rgb1=[0.6, 0.6, 0.6], rgb2=[0.6, 0.6, 0.6], width=32, height=32)
    for name in ("wood", "whiteboard", "wall"):
        spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(tex / f"{name}.png"))
    for name, m in L.MATERIALS.items():
        textures_ = ["", m["texture"]] if "texture" in m else []
        spec.add_material(name=name, textures=textures_, **{k: v for k, v in m.items() if k != "texture"})
    for light in L.LIGHTS:
        spec.worldbody.add_light(**light)


def _add_scene(spec: mujoco.MjSpec) -> None:
    world = spec.worldbody
    spec.stat.center = [0.35, 0, -0.05]
    spec.stat.extent = 1.0
    _add_look(spec)

    floor_z = TABLE_Z - L.TABLE_HEIGHT
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[4, 4, 0.05], pos=[0, 0, floor_z],
                   material="wood", contype=0, conaffinity=0)
    for name, pos, size in L.WALLS:
        world.add_geom(name=name, type=BOX, pos=[pos[0], pos[1], floor_z + size[2]], size=size,
                       material="wall", contype=0, conaffinity=0)

    for name, (lo, hi), look in L.SURFACES:
        lo, hi = np.array(lo, float), np.array(hi, float)
        world.add_geom(name=name, type=BOX, pos=(lo + hi) / 2, size=(hi - lo) / 2, **look, **SCENE_BITS)

    for name, spec_ in L.FIXTURES.items():
        body = world.add_body(name=name, pos=spec_["pos"], euler=[0, 0, spec_.get("yaw", 0)])
        for g in spec_["geoms"]:
            body.add_geom(**g, **SCENE_BITS)

    for name, obj in L.OBJECTS.items():
        z = TABLE_Z + obj["rest_z"] + 0.002
        body = world.add_body(name=name, pos=[*obj["xy"], z], euler=[0, 0, obj.get("yaw", 0)])
        body.add_freejoint(name=f"{name}_free")
        for g in obj["geoms"]:
            body.add_geom(condim=4, friction=[1.0, 0.01, 0.001], **g, **SCENE_BITS)

    for name, cam in L.CAMERAS.items():
        parent = world if cam["parent"] == "world" else spec.body(cam["parent"])
        parent.add_camera(name=name, pos=cam["pos"], xyaxes=cam["xyaxes"], fovy=cam["fovy"])
        if "housing" in cam:  # the camera's own body, visible from the other cameras
            x, y = np.array(cam["xyaxes"][:3]), np.array(cam["xyaxes"][3:])
            z = np.cross(x, y)
            half = np.array(cam["housing"])
            parent.add_geom(name=f"{name}_housing", type=BOX, size=half, pos=np.array(cam["pos"]) + z * (half[2] + 0.002),
                            xyaxes=cam["xyaxes"], material="housing", rgba=L.HOUSING_RGBA, contype=0, conaffinity=0)


def build_spec() -> mujoco.MjSpec:
    _require_meshes()
    spec = _robot_spec()
    _add_scene(spec)
    return spec


def build_model() -> mujoco.MjModel:
    spec = build_spec()
    model = spec.compile()
    _add_keyframes(spec, model)
    return spec.compile()


def arm_qpos_adr(model: mujoco.MjModel) -> list[int]:
    """qpos addresses of the 12 arm joints, in the console's order (left 1-6, right 1-6)."""
    return [model.jnt_qposadr[model.joint(f"{a}_joint{i}").id] for a in ARMS for i in range(1, 7)]


def _add_keyframes(spec: mujoco.MjSpec, model: mujoco.MjModel) -> None:
    poses = json.loads((STATION / "poses.json").read_text())
    home = poses["home_pose"]  # per arm: 6 joints + gripper (1 = open)
    keys = {
        "home": (home[0:6] + home[7:13], [home[6], home[13]]),
        "park": (poses["park_pose"], [0.0, 0.0]),
    }
    adr = arm_qpos_adr(model)
    act = {a: model.actuator(f"{a}_joint1").id for a in ARMS}
    for name, (joints, grip) in keys.items():
        qpos = model.qpos0.copy()
        qpos[adr] = joints
        ctrl = np.zeros(model.nu)
        for k, arm in enumerate(ARMS):
            ctrl[act[arm]:act[arm] + 6] = joints[6 * k:6 * k + 6]
            opening = grip[k] * GRIPPER_STROKE
            ctrl[model.actuator(f"{arm}_gripper").id] = opening
            for j in (7, 8):
                qpos[model.jnt_qposadr[model.joint(f"{arm}_joint{j}").id]] = opening
        spec.add_key(name=name, qpos=qpos.tolist(), ctrl=ctrl.tolist())

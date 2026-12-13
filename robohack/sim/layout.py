"""Layout of the known scene (Track 2 task 1), in yam_bimanual/base_link metres.

Positions come from the overhead camera (RealSense 16) frame of 2026-12-13, 13:33:
pixels back-projected onto the table plane, at each object's top height, through the
sim's overhead camera (scripts/calibrate_sim_camera.py). Expect 1-3 cm of error.
Heights are guesses (no depth calibration on the relay yet). Re-run the script and
update this file when the layout changes.

Table top is at z = -0.16 (safety.json); the arm bases stand at z = 0 on an
aluminium frame in front of the table's near edge (x = 0.08). Object `rest_z` is
the height of the body origin above the table when the object lies flat.
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

STATION = Path(__file__).resolve().parent.parent / "assets" / "station"
TABLE_Z = -0.16
TABLE_HEIGHT = 0.74  # table top above the floor (only for the floor's position)

BOX = mujoco.mjtGeom.mjGEOM_BOX
CYL = mujoco.mjtGeom.mjGEOM_CYLINDER
CAPSULE = mujoco.mjtGeom.mjGEOM_CAPSULE
SPHERE = mujoco.mjtGeom.mjGEOM_SPHERE
ELLIPSOID = mujoco.mjtGeom.mjGEOM_ELLIPSOID

# ---- look ---------------------------------------------------------------------
# Base colours (rgba). scripts/calibrate_sim_camera.py --fit-colors tunes them so the overhead
# render matches the real frame pixel for pixel, and writes the result to sim_colors.json,
# which overrides these defaults.
COLORS = {
    "table": [0.64, 0.62, 0.61, 1], "side_table": [0.63, 0.65, 0.67, 1], "frame": [0.55, 0.56, 0.58, 1],
    "control_box": [0.75, 0.75, 0.75, 1], "black_unit": [0.08, 0.08, 0.08, 1], "robot": [0.06, 0.06, 0.06, 1],
    "housing": [0.72, 0.72, 0.74, 1], "tray": [0.19, 0.18, 0.16, 1], "button_base": [0.8, 0.8, 0.82, 1],
    "button_top": [0.8, 0.08, 0.08, 1], "orange_block": [0.95, 0.42, 0.05, 1], "blue_cube": [0.2, 0.35, 0.7, 1],
    "red_cube": [0.8, 0.1, 0.25, 1], "orange_cube": [0.95, 0.45, 0.05, 1], "purple_cube": [0.35, 0.12, 0.55, 1],
    "hex_key": [0.08, 0.08, 0.09, 1], "screwdriver": [1.0, 0.45, 0.05, 1], "steel": [0.55, 0.56, 0.6, 1],
    "apple": [0.75, 0.1, 0.08, 1],
}
COLORS_FILE = STATION / "sim_colors.json"
if COLORS_FILE.exists():
    COLORS.update(json.loads(COLORS_FILE.read_text())["colors"])
ROBOT_RGBA = COLORS["robot"]
HOUSING_RGBA = COLORS["housing"]

# Materials carry texture and shading; geom rgba (from COLORS) sets the colour.
MATERIALS = {
    "whiteboard": dict(texture="whiteboard", texrepeat=[2, 2], texuniform=True, specular=0.6, shininess=0.7,
                       reflectance=0.04),
    "wood": dict(texture="wood", texrepeat=[3, 3], texuniform=True, specular=0.15, shininess=0.3),
    "wall": dict(texture="wall", texrepeat=[1, 1], texuniform=True, specular=0.0, shininess=0.1),  # >0: pow(0, 0) renders black
    "robot": dict(specular=0.25, shininess=0.35),        # black anodised / powder coat
    "aluminium": dict(specular=0.5, shininess=0.5),
    "housing": dict(specular=0.5, shininess=0.5, emission=0.4),  # D405 shells read brighter than white under the room light
    "matte": dict(specular=0.05, shininess=0.1),         # painted wood blocks, tray
    "plastic": dict(specular=0.4, shininess=0.6),        # button, screwdriver handle
    "metal": dict(specular=0.8, shininess=0.8),          # hex keys, screwdriver shaft
    "fruit": dict(specular=0.5, shininess=0.5),
}

# Office lighting, matched to the real overhead frame: diffuse ceiling light, brighter toward
# the far right of the table (window / ceiling panel there), darker near the robot. Shadows
# are all but invisible in the real frames (diffuse room light), so no light casts them.
LIGHTING = dict(ambient=[0.42, 0.42, 0.42], headlight=[0.04, 0.04, 0.04])
LIGHTS = [
    dict(name="ceiling", pos=[0.4, 0.0, 2.2], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
         diffuse=[0.12, 0.12, 0.12], specular=[0.2, 0.2, 0.2], castshadow=False),
    dict(name="far_right", pos=[1.7, -0.9, 1.3], dir=[-1.2, 0.75, -1.45], type=mujoco.mjtLightType.mjLIGHT_SPOT,
         cutoff=55, exponent=2, diffuse=[0.42, 0.42, 0.42], specular=[0.3, 0.3, 0.3], castshadow=False),
    dict(name="window", pos=[2.5, -1.5, 1.0], dir=[-1, 0.6, -0.3], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
         diffuse=[0.08, 0.08, 0.085], specular=[0, 0, 0], castshadow=False),
]

# Room around the table (visual only), so the wrist cameras see walls, not a void.
# name, (x, y) centre, half sizes.
WALLS = [
    ("wall_far", (3.2, 0.0), (0.05, 4.0, 1.4)),
    ("wall_left", (0.5, 3.2), (4.0, 0.05, 1.4)),
    ("wall_right", (0.5, -3.2), (4.0, 0.05, 1.4)),
    ("wall_back", (-2.5, 0.0), (0.05, 4.0, 1.4)),
]


def _look(color: str, material: str) -> dict:
    return dict(rgba=COLORS[color], material=material)


# ---- geometry -------------------------------------------------------------------
# name, (lo corner, hi corner), look. Fixed boxes; everything here collides.
SURFACES = [
    ("table", ([0.08, -0.64, TABLE_Z - 0.03], [1.0, 0.50, TABLE_Z]), _look("table", "whiteboard")),
    # A second white board/table right of the station; the screwdriver and apple sit on it.
    ("side_table", ([0.08, -1.2, TABLE_Z - 0.03], [1.0, -0.64, TABLE_Z]), _look("side_table", "whiteboard")),
    # Aluminium frame the arm bases stand on.
    ("arm_frame", ([-0.07, -0.62, TABLE_Z - 0.03], [0.07, 0.62, 0.0]), _look("frame", "aluminium")),
    # Electronics on the near edge between the arms: white fan box and a black unit.
    ("control_box", ([0.06, 0.04, TABLE_Z], [0.15, 0.15, 0.01]), _look("control_box", "plastic")),
    ("control_box_fan", ([0.075, 0.07, 0.01], [0.125, 0.12, 0.012]), _look("black_unit", "matte")),
    ("black_unit", ([-0.01, -0.045, 0.0], [0.05, 0.015, 0.05]), _look("black_unit", "matte")),
]


def _l_key(long: float, short: float, r: float, short_sign: int = 1) -> list[dict]:
    """Hex key: an L of two capsules. Long arm along +x from the bend, short arm along ±y."""
    return [
        dict(type=CAPSULE, fromto=[0, 0, 0, long, 0, 0], size=[r, 0, 0], mass=0.2 * long, **_look("hex_key", "metal")),
        dict(type=CAPSULE, fromto=[0, 0, 0, 0, short_sign * short, 0], size=[r, 0, 0], mass=0.2 * short,
             **_look("hex_key", "metal")),
    ]


def _tray(radius: float, depth: float, wall: float = 0.008, n: int = 32) -> list[dict]:
    """Round shallow bin: floor disc, a ring of wall segments and a rounded rim."""
    look = _look("tray", "matte")
    geoms = [dict(type=CYL, size=[radius, 0.003, 0], pos=[0, 0, 0.003], **look)]
    half_len = np.pi * radius / n * 1.05
    for k in range(n):
        a = 2 * np.pi * k / n
        r = radius - wall / 2
        geoms.append(dict(type=BOX, size=[wall / 2, half_len, depth / 2], pos=[r * np.cos(a), r * np.sin(a), depth / 2],
                          euler=[0, 0, a], **look))
        a0, a1 = a - np.pi / n, a + np.pi / n  # rim: chord between neighbouring wall joints
        geoms.append(dict(type=CAPSULE, size=[wall / 2 + 0.001, 0, 0],
                          fromto=[r * np.cos(a0), r * np.sin(a0), depth, r * np.cos(a1), r * np.sin(a1), depth], **look))
    return geoms


def _cube(half: float, color: str) -> list[dict]:
    return [dict(type=BOX, size=[half] * 3, mass=600 * (2 * half) ** 3, **_look(color, "matte"))]  # ~wood


# Fixed in place: the round tray (the sorting bin) and the big red button.
FIXTURES = {
    "tray": dict(pos=[0.306, 0.205, TABLE_Z], geoms=_tray(radius=0.135, depth=0.03)),
    "button": dict(pos=[0.391, -0.303, TABLE_Z], geoms=[
        dict(type=CYL, size=[0.058, 0.017, 0], pos=[0, 0, 0.017], **_look("button_base", "aluminium")),
        dict(type=CYL, size=[0.045, 0.010, 0], pos=[0, 0, 0.044], **_look("button_top", "plastic")),
        dict(type=ELLIPSOID, size=[0.045, 0.045, 0.008], pos=[0, 0, 0.054], **_look("button_top", "plastic")),
    ]),
}

# Loose parts, each a free body, where they lay on 2026-12-13.
OBJECTS = {
    "orange_block": dict(xy=[0.325, -0.150], yaw=0.94, rest_z=0.0225, geoms=[
        dict(type=BOX, size=[0.05, 0.036, 0.0225], mass=0.1, **_look("orange_block", "matte"))]),
    "blue_cube": dict(xy=[0.453, -0.066], yaw=0.1, rest_z=0.022, geoms=_cube(0.022, "blue_cube")),
    "red_cube": dict(xy=[0.560, -0.468], yaw=0.05, rest_z=0.022, geoms=_cube(0.022, "red_cube")),
    "orange_cube": dict(xy=[0.564, -0.517], yaw=0.05, rest_z=0.022, geoms=_cube(0.022, "orange_cube")),
    "purple_cube": dict(xy=[0.436, -0.464], yaw=0.5, rest_z=0.015, geoms=_cube(0.015, "purple_cube")),
    # Hex keys: xy is the bend, yaw the long arm's heading.
    "hex_key_large": dict(xy=[0.529, 0.181], yaw=-1.83, rest_z=0.004, geoms=_l_key(0.127, 0.042, 0.004)),
    "hex_key_medium": dict(xy=[0.368, -0.420], yaw=-1.56, rest_z=0.003, geoms=_l_key(0.087, 0.030, 0.003, -1)),
    "hex_key_small": dict(xy=[0.416, -0.187], yaw=1.64, rest_z=0.003, geoms=_l_key(0.068, 0.017, 0.003)),
    "hex_key_tiny": dict(xy=[0.416, -0.052], yaw=1.48, rest_z=0.0025, geoms=_l_key(0.053, 0.014, 0.0025)),
    # Origin at the end of the handle; handle 10 cm, shaft 4.5 cm.
    "screwdriver": dict(xy=[0.456, -0.750], yaw=0.73, rest_z=0.013, geoms=[
        dict(type=CAPSULE, fromto=[0, 0, 0, 0.1, 0, 0], size=[0.013, 0, 0], mass=0.04, **_look("screwdriver", "plastic")),
        dict(type=CAPSULE, fromto=[0.1, 0, 0, 0.145, 0, 0], size=[0.003, 0, 0], mass=0.01, **_look("steel", "metal")),
    ]),
    "apple": dict(xy=[0.601, -0.733], rest_z=0.04, geoms=[
        dict(type=SPHERE, size=[0.04, 0, 0], mass=0.18, **_look("apple", "fruit"))]),
}

# Overhead RealSense (relay id 16). Orientation and x, z from the station calibration
# (overhead_T_*_base_cam.npy). y is their mean: the left- and right-base files disagree by
# 0.2 m. The field of view is fitted to the real frame and matches a D435's colour sensor.
OVERHEAD_POS = [0.0481, 0.043, 0.8727]
OVERHEAD_FOVY = 42.0


def _overhead_camera() -> dict:
    R = np.load(STATION / "overhead_T_left_base_cam.npy")[:3, :3]  # OpenCV: z forward, y down
    xyaxes = np.concatenate([R[:, 0], -R[:, 1]])  # MuJoCo looks along -z with +y up
    return dict(parent="world", pos=OVERHEAD_POS, xyaxes=xyaxes.tolist(), fovy=OVERHEAD_FOVY)


def _wrist_camera(arm: str, tilt_deg: float = 20.0) -> dict:
    # On top of the gripper (grasp -x side), looking along the approach axis and tipped toward
    # the fingertips, which then sit at the bottom of the frame as on the real D405s.
    # Placed by eye against the real frames, not calibrated.
    c, s = np.cos(np.deg2rad(tilt_deg)), np.sin(np.deg2rad(tilt_deg))
    return dict(parent=f"{arm}_grasp", pos=[-0.075, 0, -0.09], xyaxes=[0, -1, 0, -c, 0, s], fovy=58.0,
                housing=[0.021, 0.021, 0.0115])  # D405: 42 x 42 mm face, 23 mm deep


CAMERAS = {
    "top": _overhead_camera(),               # relay id 16
    "left_wrist": _wrist_camera("left"),     # relay id 10
    "right_wrist": _wrist_camera("right"),   # relay id 4
}

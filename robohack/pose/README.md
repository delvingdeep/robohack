# Object poses and free space (`robohack.pose`, `robohack.cloud`)

Real-time 6D poses of objects on the table, in an arm's base frame, from the station's
RGB-D cameras. Read-only: frames come from the Jetson's camera relay (GET), and nothing
is ever sent to the robot.

```
relay rgbd-raw.npz ──► robohack.pose.live ──► local geometry (depth only)          ─┐
                                         └──► POST /perceive on the cloud server    ─┴─► JSON per frame
                                              (Grounding DINO boxes + SAM2 masks,
                                               then the same geometry)
```

## Run

Forward the relay port first (see the main README). Also forward the teleop bridge (`-L 18113:127.0.0.1:8113`): its `GET /status` carries the
live joints, used for the wrist cameras and for cutting the arms out of the point cloud.

```bash
uv sync --extra pose
# all three cameras fused, poses in the left arm's base frame, one JSON line per set
uv run --extra pose python -m robohack.pose.live --cameras top,left,right --arm left
# saved frames
uv run --extra pose python -m robohack.pose.live --npz top=top.npz --overlay out.png
```

Views are fused in one base frame before anything is segmented, so an object's pose does
not depend on which camera saw it; each object lists `seen_by`. Frame sets captured more
than 100 ms apart are refused. Model masks of the same class from different cameras are
merged when their table footprints overlap.

Cloud server (GPU host, e.g. the Nebius VM) with the demo page and model switching:

```bash
# on the GPU host: localhost only, reach it through an SSH tunnel
uv sync --extra cloud-gpu
ROBOHACK_PRELOAD=gdino-sam2 uv run --extra cloud-gpu uvicorn robohack.cloud.server:app --host 127.0.0.1 --port 8700
# on the laptop
ssh -fN -L 8700:127.0.0.1:8700 <user>@<gpu-host>
uv run --extra pose python -m robohack.pose.live --cameras top,left,right --cloud http://127.0.0.1:8700
# open http://127.0.0.1:8700 : input (colour, depth) and output (masks, poses, table map)
# for every camera, a model switcher, the objects to look for, and time per stage
```

Replay (`--replay`, `robohack/pose/replay.py`): a synthetic station scene with depth for all
three cameras (top through the real overhead calibration, wrists at two of the calibration's
arm poses), moving slowly, with the true poses sent along. The page has its own channel for
it (Frames: Live / Replay), a 3D view (fused points, cameras, object boxes and axes, true
poses dashed, free spot) and an error column against the truth.

With a model selected, poses come from depth and names from the model's masks (`fusion:
hybrid`, the default): masks miss shaded sides and edges, which put poses 4-17 mm off on
replay, against 1-1.7 mm with hybrid. Masks that cover no depth object (thin, flat parts)
are added from the masks alone. `--inflight 3` keeps several frame sets in flight.

Models (`robohack/cloud/models.py`): `depth` (no model), `gdino-sam2` (Grounding DINO + SAM 2.1),
`sam3` (gated: request access to `facebook/sam3` on Hugging Face and log in on the server).
Switch on the page, or per request with `--model`. A model loads on first use and stays on
the GPU; one that cannot load falls back to depth-only with the reason shown. Frames are sent
compact (JPEG + 16-bit depth PNG, ~85 KB for three cameras instead of ~5 MB; `--raw` for npz).
Cameras without depth (relay in RGB-only mode) still get 2D masks. `ROBOHACK_DEVICES` puts
models on different GPUs on a multi-GPU machine.

## Output

```json
{"frame_id": "left_base", "mode": "detector+sam2",
 "table": {"normal": [...], "height_m": -0.16, "fit_rms_m": 0.002},
 "objects": [{"id": 1, "label": "bolt", "score": 0.81, "pos_m": [x, y, z], "yaw_deg": 30.0,
              "quat_wxyz": [...], "size_m": [L, W, H], "workspace_margin_m": [...], "reachable": true}],
 "free_spot": {"pos_m": [x, y, z], "free_radius_m": 0.08}}
```

Object frame: z = table normal (up), x = the object's long side (pointing away from the
robot), origin = centre of its bounding box. `free_spot` is the table point inside the
arm's guard workspace with the most clear room around it.

## Cameras and calibration

| Camera | Pose in the arm base | Depth |
|---|---|---|
| top D435 (16) | `assets/station/overhead_T_<arm>_base_cam.npy` | yes, when the relay has depth calibration |
| left / right wrist D405 (10 / 4) | FK(joints) x `T_grasp_camera` from `assets/station/wrist_cameras.json` | needs relay depth calibration |

Wrist cameras need the 12 current joints: from the teleop bridge's `/status` (`joints_rad`),
or the operator console's `/api/status` when it runs.
Lens distortion from the frame metadata is removed when back-projecting.

## Accuracy

Synthetic scene, three boxes, 1 mm depth noise (`tests/test_pose_synthetic.py`):

| Camera(s) | Position error |
|---|---|
| top only | 0.7-1.0 mm |
| one oblique wrist-like view | 0.8-3.7 mm (sees only some faces) |
| top + 2 side views fused | 1.1-1.5 mm |

* Synthetic top-camera frames through the real extrinsic and intrinsics (1 mm depth noise):
  position ~1 mm, yaw <0.5 deg, size ~1-2 mm (`tests/test_pose_synthetic.py`).
* Real accuracy is bounded by the camera calibration: ~6 mm RMS on the calibration board,
  with the two arms' estimates of the top camera ~2 cm apart. Both files are marked
  experimental by the station.
* The camera calibration used a 0.5 m arm spacing while `model.xml` places the bases
  0.7 m apart. Poses here are per arm base, so they do not depend on that number;
  anything converted to the model world does.
* Depth alone cannot separate parts thinner than ~8 mm from the table, and transparent
  surfaces read badly. Use the cloud models (masks) for those.

## Full 6D with FoundationPose (optional)

The depth step gives upright boxes (position, yaw, size). FoundationPose (NVlabs, CVPR 2024,
NVIDIA non-commercial licence) fits a known shape to the image and depth and returns the
full rotation, tilt included. It runs as its own service next to the cloud server
(`robohack/cloud/foundationpose_service.py`, setup in `robohack/cloud/setup_foundationpose.sh`)
and is switched on per request or on the demo page ("Full 6D"):

- `refine`: start from each depth box and refine it: ~40-130 ms per object on an RTX PRO 6000.
- `register`: search all rotations from the object's mask: ~0.4-0.6 s per object.

Shapes: objects named like cube/block/box/brick/rack are modelled as boxes of their measured
size; others need a mesh in `robohack/assets/meshes/` (see the README there).

Measured 2026-12-13:
- Replay (synthetic): both modes match the true poses to 1.0-1.6 mm, like the depth boxes.
- Live, top camera only: **not reliable yet**. Upright cubes came out tilted 15-35 deg. The
  objects are only 10-60 px wide from ~0.9 m, and boxes measured from depth are often
  wrong (touching cubes or shadows merged), so the fitted shape doesn't match the object.
  Results are flagged `check: "unsure: ..."` when the fit tilts the object over 10 deg or
  moves it over 15 mm from the depth box (a really tilted object is flagged too: check by eye). Likely fixes: the wrist D405s with depth (objects fill
  far more of the image), true sizes or meshes per object instead of measured boxes.

## Trajectory planning (plans only)

`robohack/plan/planner.py` plans a pick-and-place from the perceived scene; the demo page's
"Plan a pick-and-place" panel and `POST /plan?source=live|replay {"object_id", "target_xy"?, "arm"?}`
call it. **Nothing is sent to the robot.**

- Steps: start, above the object, grasp, lift, above the target, place, retreat. Lowering,
  lifting and retreat are straight vertical lines; the moves between them are in joint space.
- IK on the station's MuJoCo model with joint limits. The gripper points down, or leans out
  20-35 deg when the target is past a straight-down reach (~0.5 m from the arm's base). The
  fingers are turned to the object's yaw with the last wrist joint.
- Timing and spacing follow the station's own limits in `safety.json` (0.35 rad/s, 0.06 rad
  between waypoints, 600 waypoints).
- Every sample is checked: table, other objects, other arm (held still), joint limits, and
  the teleop guard's workspace box.
- Default target: the free spot. If that is out of reach for the arm, it is moved towards
  the arm in 3 cm steps, keeping clear of other objects.
- Arm: the nearer one first, then the other.

Measured 2026-12-13: replay, 6 of 6 objects planned (0.2-0.8 s each, ~20-23 s motions);
live, 2 of 16 (cluttered table: the rest out of reach, no clear spot in reach, or a path
too close to another object).

Before anyone executes these plans:
- The teleop guard keeps the gripper 10 cm above its table, so it refuses every grasp.
- The cameras see the table at z ~ 0.00 m in the left arm's base frame; the robot model and
  safety file say -0.16 m. Plans use the table the cameras see. If the model is right, the
  calibration is 16 cm off in height and live plans are wrong by that much.
- Which way the fingers close relative to the gripper frame is not verified; the planner
  tries all four 90-deg turns.

## Live joints: arm naming (resolved 2026-12-13)

The teleop bridge (`/status` `joints_rad`) reports the arms in the **opposite order** to the
camera calibration: its first six joints belong to the calibration's *right* arm (-y side),
its last six to the *left*. Three independent checks agree:

* FK skeletons drawn on the top image land on both grippers only with the halves swapped
  (as reported they miss by ~130 px);
* swapped, the left wrist camera is predicted to face the room and the right one to look
  across the table, which is what cameras 10 and 4 show;
* robohack's FK reproduces the calibration's own 36 joint-to-gripper checks exactly, so the
  model and frames are not the cause.

A likely reason is naming from the operator's side (facing the robot, the operator's left
is the robot's right). `assets/station/live_joints.json` records each source's order and
`live.py` reorders accordingly. Re-check after any CAN or cable change:

```bash
uv run python -m robohack.pose.check_arms --out arms.png   # green = right,left; yellow = left,right
```

The operator console's order (port 8096) is still unverified, and the viewer
(`robohack.viz`) feeds console joints to FK as left,right.

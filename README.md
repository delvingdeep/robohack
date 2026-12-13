# robohack

Track 2 industrial tasks on the bimanual YAM station.

## Live station viewer (read-only)

A local web page that shows the station's four cameras, colorized depth, joint
state, end-effector poses and workspace margins. It **never sends commands** to
the robot: the only operator-console route it calls is `GET /api/status`.

### 1. Forward the Jetson's sensor ports

The viewer expects these ports on your machine:

| Local port | Jetson port | Service |
|---|---|---|
| 18089 | 8089 | RealSense camera relay (16 = top, 10 = left wrist, 4 = right wrist) |
| 18090 | 8090 | Arducam relay (18) |
| 18096 | 8096 | YAM operator console (`/api/status` only) |

```bash
ssh -N -o ServerAliveInterval=15 \
  -L 18089:127.0.0.1:8089 -L 18090:127.0.0.1:8090 -L 18096:127.0.0.1:8096 \
  <user>@<jetson-host>
```

Ask the team for the Jetson host and login.

### 2. Run the viewer

```bash
uv sync
uv run python -m robohack.viz.server   # then open http://localhost:8765
```

### Endpoints

| Route | Returns |
|---|---|
| `/` | The viewer page |
| `/cam/<id>` | MJPEG stream proxied from the relay |
| `/depth/<id>.png?near=0.15&far=1.5` | One colorized depth frame (needs depth calibration on the relay) |
| `/api/cameras` | Relay health for every camera |
| `/api/status` | Console status plus `ee`: per-arm pose, tilt, height above table and workspace margin |
| `/api/workspace` | Per-arm Cartesian workspace boxes used by the station's safety guard |

### Notes

- Kinematics come from the station's calibrated MuJoCo model in
  `robohack/assets/station/` (`robohack/kin/fk.py`). Frame is
  `yam_bimanual/base_link`: +x forward, +y left, +z up.
- `safety.json` mirrors the Jetson's deployed guard limits. The guard keeps
  each grasp point at least 0.1 m above the table and limits joint steps to
  0.06 rad per 100 ms.
- If `/api/status` returns 502, the operator console on the Jetson is not
  running; cameras still work.

## MuJoCo station simulator

A digital twin of the known scene (task 1): the calibrated bimanual YAM model,
i2rt's linear_4310 gripper with working fingers, the table, tray, blocks, cubes,
hex keys, button, screwdriver and apple where they lay on 2026-12-13, and the
overhead and wrist cameras.

```bash
uv sync
uv run python -m robohack.sim.fetch_meshes      # once: i2rt arm and gripper meshes (MIT)
uv run python -m robohack.sim                   # interactive viewer (Control panel drives actuators)
uv run python -m robohack.sim demo --gif pick.gif   # scripted pick and place
uv run pytest tests
```

```python
from robohack.sim.env import StationSim
sim = StationSim()                        # home pose; StationSim(key="park") also works
q = sim.ik("right", pos=[0.33, -0.15, -0.04], down=True, yaw=0.0)
sim.move_to(q)                            # 100 ms steps, ≤ 0.06 rad per joint per step
sim.move_linear("right", [0.33, -0.15, -0.14], down=True, yaw=0.0)
sim.set_gripper("right", 0.0); sim.step(5)
rgb = sim.render("top", realistic=True)   # looks like a relay frame (noise, blur, stamp, MJPEG)
depth = sim.render_depth("top")
```

What matches the real station, and how:

| Aspect | How it was matched |
|---|---|
| Kinematics, joint limits, TCP | The station's calibrated `model-linear-4310-20261204.xml`, unmodified. The sim TCP equals `robohack.kin.fk` (tested). |
| Commands | 12 joints in the console's order and calibration, gripper 0–1 (1 = open), 100 ms control period, the guard's 0.06 rad step clamp. |
| Overhead camera | Pose from `overhead_T_*_base_cam.npy`; field of view (42°, a D435) fitted to the real frame. |
| Object layout | Back-projected from the real overhead frame (`scripts/calibrate_sim_camera.py`), 1–3 cm error. |
| Colours | Fitted per object to the real frame, all within 1/255 median (`--fit-colors` → `assets/station/sim_colors.json`). |
| Lighting | Brighter toward the far right, faint shadows, as in the real room (about 7% residual variation across the table). |
| Image pipeline | 640×360, JPEG quality 80 with 4:2:0 chroma (read from the relay's frames), measured sensor noise, the relay's timestamp box. |

For sim-to-real, `robohack.sim.randomize.randomize(sim, rng)` jitters lighting and
exposure, white balance, colours, camera pose and field of view, object poses,
friction, mass, actuator gains and the image pipeline around those calibrated values.
`robohack.sim.camera.mask_stamp()` blacks out the timestamp box; apply it to real and
sim frames alike before a learned policy sees them.

Known gaps: the wrist-camera mounts and the actuator response are estimates, not
calibrations; object heights are guesses (relay depth is not calibrated); the room
behind the table is plain walls, not the real office.

When the table layout changes, grab a new overhead frame, re-pick the pixels in
`scripts/calibrate_sim_camera.py`, update `robohack/sim/layout.py`, and refit colours:

```bash
curl -o top.jpg http://127.0.0.1:18089/16/snapshot.jpg
uv run python scripts/calibrate_sim_camera.py --frame top.jpg --fit-colors --out overlay.png
```

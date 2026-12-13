# robohack

Track 2 industrial tasks on the bimanual YAM station.

- [Teleop data collection on the Jetson](jetson/README.md): STAR102 leaders → YAM followers, with camera and state logging.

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

# Teleop data collection on the Jetson

Leader-follower teleoperation of the bimanual YAM station with STAR102 leader
arms, plus a camera and state logger. These scripts run **on the Jetson**. Copy
this folder there (for example to `~/yash-collect/`):

```bash
scp -r jetson <user>@<jetson-host>:~/yash-collect
```

Ask the team for the Jetson host and login.

## How it works

```
STAR102 leaders (USB serial) ──► station bridge (guarded) ──► YAM followers (CAN)
                                     ▲            │ status (read-only)
        record_star102_lerobot.py ───┘            ▼
        --no-cameras, 20 Hz              episode_logger.py ◄── camera relay :8089
        → control/ (LeRobot dataset)     10 Hz → log/ (JPEGs + state)
```

Control and logging run as **separate processes**. The station's recorder does
camera capture inside its control loop, which made the bridge stop with
`LeRobot input stalled` (it needs a new command at least every 250 ms). So
control runs with `--no-cameras`, and `episode_logger.py` saves the cameras on
its own. If the logger is slow or crashes, control is unaffected.

## Before a session

1. **Free the motors.** Stop the BluPe controller/motor worker, so nothing else
   holds the CAN buses. Get the station owner's OK first.
2. **Power on.** Turn on both YAM arms and both leader arms (the leaders need
   their own servo power).
3. **Check the buses.** `python3 tools/can_ack_check.py` should report both
   followers `DETECTED`. If a bus reports `NOT DETECTED` and the kernel log shows
   `gs_usb ... failed to xmit URB err=-32`, replug that CANable's **USB** plug and
   then bring the interface up:
   `sudo ip link set canX up type can bitrate 1000000`.
4. **Check the leaders.** Leader ports are configured in
   `~/blupe-evals/config/star102_leader_ports.json` (left/right USB socket paths).
   `tools/leader_check.py` opens each port once and shows which one moves.
5. **Start the bridge** (does not move the arms):
   ```bash
   systemd-run --user --unit=abc-bridge --property=Nice=0 --working-directory=$HOME/blupe-evals \
     /usr/bin/taskset -c 3-5 $HOME/i2rt/.venv/bin/python scripts/serve_star102_lerobot.py \
     --physical --port 8114 --web-port 8113
   ```
   Its page (port 8113) has **Park at zero and power off**. Clear a latched fault
   with the bridge's `clear_fault` method.

## Collect an episode

```bash
ssh -t <user>@<jetson-host> '~/yash-collect/collect.sh "pick up the orange block and place it in the tray" 120 10'
```

The arguments are the task description, the length in seconds (up to 290) and
the camera rate in Hz (1–15). It loads for about 25 seconds with a counter,
then prints `>>> READY: arms are following the leaders`. Only then move the
leaders. At the end it prints the control rate and the camera counts. Ctrl-C ends the episode, and the arms hold their position.
Pose the leaders like the arms before each run, and keep someone at the
emergency stop.

Each episode is saved to `episodes/ep_<date_time>/`:

| Path | Contents |
|---|---|
| `control/` | LeRobot dataset, 20 Hz: `observation.state` (follower) and `action` (accepted motor command), 14 values each (6 joints + gripper per arm, radians, grippers 0 closed to 1 open), plus `observation.elapsed_s`. `teleop_session.json` holds the run receipt (outcome, control_fps, gaps) |
| `log/cams/<top,left,right>/*.jpg` | Original camera JPEGs at the logger rate |
| `log/cams.jsonl` | One row per image: save time, role, file, `capture_monotonic`, relay sequence |
| `log/state.jsonl` | Follower joints and grippers from the bridge's `status`, with timestamps |
| `log/meta.json` | Task, rate, start and end, counts, errors |
| `ep_*.logger.txt` | Logger progress output |

`log/` timestamps are `time.monotonic()` on the Jetson, the same clock as the
relay's `X-Capture-Monotonic`. Merge by timestamp when converting for training.

## Known issues

- **CH340 leader adapters freeze when a port is reopened.** The kernel logs
  `failed to send control message: -110` and the port fails with
  `Input/output error`. Replug that leader's USB cable. The bridge opens the
  leaders once and keeps them open, so this mainly affects restarts and probes.
- **The ABC attended recorder fails its camera check on this Jetson.** It rejects
  frames older than 250 ms, and the relay occasionally serves frames 260–270 ms old.
  That's why we use the separate logger.
- **The logger must only call the bridge's `status` method.** The bridge's
  `leader` method has side effects in direct-follow mode: it starts the command
  stream and can hold the arms.

## Optional: top camera without depth

`overrides/zzzzzzzz-session-top-rgb-only.conf` is a temporary systemd drop-in
that turns off depth processing for the top camera, which makes its frames
fresher (median 143 → 110 ms). Install instructions are in the file. It lives in
`/run` and goes away on reboot.

## Provenance: what is ours and what we use

**Created here (this folder):**

| File | Purpose |
|---|---|
| `episode_logger.py` | Read-only logger: 3 camera JPEGs + follower state at a fixed rate |
| `collect.sh` | Runs control and logger together for one episode |
| `tools/can_ack_check.py` | One-frame CAN acknowledgment test per arm |
| `tools/leader_check.py` | Single-open leader stream, to check leaders and tell left from right |
| `overrides/zzzzzzzz-session-top-rgb-only.conf` | Temporary camera relay drop-in |

**Used from the station's Jetson (station owner's code, not in this repo):**

| Component | Path on the Jetson | Role |
|---|---|---|
| Teleop bridge | `~/blupe-evals/scripts/serve_star102_lerobot.py`, `YAM_control/lerobot_bridge.py`, `scripts/star102_yam_test.py` | Owns the motors. Joint limits, workspace and collision checks, tracking-error stop, input freshness |
| Leader reader | `~/blupe-evals/scripts/stream_star102.py`, `YAM_control/leader_input.py` | Reads STAR102 servos |
| Leader port config | `~/blupe-evals/config/star102_leader_ports.json` | Left/right USB socket paths and calibration references |
| Control recorder | `~/blupe-evals/scripts/record_star102_lerobot.py` + `~/lerobot-star102-yam` | Drives leader → follower and writes the LeRobot dataset |
| Camera relay | `~/blupe-evals/YAM_control/camera_relay.py` (`yam-playground-cameras.service`) | Serves `/<id>/snapshot.jpg` on port 8089 |
| Motor SDK | `~/i2rt` (i2rt) and the native CAN driver | YAM motor control |
| Leader SDK | `fashionstar_uart_sdk` | STAR102 servo protocol |

**Open source, used but not modified:**
[LeRobot](https://github.com/huggingface/lerobot) for the dataset format, and
[amazon-far/abc](https://github.com/amazon-far/abc) as the intended training
stack (ABC-DiT/VLA pretrained on ABC-130k). The station also has an ABC attended
recorder (`~/abc-teleop-trial`), which we tried but don't use because of its
camera check.

## Changes made on the station (2026-12-13)

- `~/blupe-evals/config/star102_leader_ports.json`: left/right set to the current
  sockets (`usb-0:2.3.3` left, `usb-0:2.3.4` right), confirmed by unplugging only
  the left leader. The original is saved as `star102_leader_ports.json.bak-20261213-125954`.
- The camera relay drop-in above, installed in `/run` (temporary).
- `abc-bridge` (and `abc-ui`) started as transient user units. Stop them with
  `systemctl --user stop abc-bridge abc-ui`, then restart BluPe services as the
  station owner normally does.

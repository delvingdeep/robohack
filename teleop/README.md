# Teleop data collection

Leader-follower teleoperation of the bimanual YAM station with STAR102 leader
arms, plus logging of both arms' state and the top and wrist cameras. Everything
here runs **on the station's Jetson**.

## Layout

| Path | Purpose |
|---|---|
| `collect_episode.sh` | Records one episode: leader → follower control plus camera and state logging |
| `collect_episode_smooth.sh` | Smooth variant of `collect_episode.sh`: needs the smooth bridge, uses the cameras-only logger, saves to `episodes_smooth/` |
| `camera_logger.py` | Cameras-only logger (never calls the bridge), used by the smooth variant |
| `start_bridge.sh` | (Re)starts the bridge: `smooth` (leader read ~40–50 Hz) or `normal` (stock ~20 Hz). Refuses while the arms are powered |
| `smooth/sitecustomize.py` | Smooth-mode startup hook: shortens the leader reader's wait between reads. No station files are changed |
| `tools/quiet_station.sh` | Pauses or resumes the HD video stream and observer camera to free CPU |
| `control_panel.py` | Web page (port 8130): **Go to zero, keep power on**, Park at zero + power off, Clear fault, live joint angles |
| `follow_direct.py` | Our 30 Hz direct-follow control client (default control mode) |
| `episode_logger.py` | Read-only logger: 3 camera JPEGs + follower state at a fixed rate |
| `tools/check_can_buses.py` | Checks that each follower arm's CAN bus has powered motors (one-frame ACK test) |
| `tools/watch_followers.py` | Live follower joint angles (read-only), for lining the arms up with the leaders' zero pose |
| `tools/clear_fault.py` | Clears a latched bridge fault so a new session can start |
| `tools/check_leaders.py` | Opens each leader port once and shows which leader moves (left/right check) |
| `config/camera_top_rgb_only.conf` | Temporary camera relay drop-in: top camera without depth, for fresher frames |

## Install on the Jetson

```bash
git clone https://github.com/delvingdeep/robohack.git ~/robohack
cd ~/robohack/teleop
```

Ask the team for the Jetson host and login. Episodes are written to
`teleop/episodes/`, which git ignores.

## How it works

```
STAR102 leaders (USB serial) ──► station bridge (guarded) ──► YAM followers (CAN)
                                     ▲            │ status (read-only)
        record_star102_lerobot.py ───┘            ▼
        --no-cameras, 20 Hz              episode_logger.py ◄── camera relay :8089
        → control/ (LeRobot dataset)     10 Hz → log/ (JPEGs + state)
```

Control and logging run as **separate processes**. The station's recorder
captures cameras inside its control loop, which made the bridge stop with
`LeRobot input stalled` (it needs a new command at least every 250 ms). So
control runs with `--no-cameras`, and `episode_logger.py` saves the cameras on
its own. If the logger is slow or crashes, control is unaffected.

## Before a session

1. **Free the motors.** Stop the BluPe controller/motor worker, so nothing else
   holds the CAN buses. Get the station owner's OK first.
2. **Power on.** Turn on both YAM arms and both leader arms. The leaders need
   their own servo power, separate from USB.
3. **Check the follower buses.**
   ```bash
   python3 tools/check_can_buses.py
   ```
   Both arms should report `DETECTED`. If one reports `NOT DETECTED` and the kernel
   log shows `gs_usb ... failed to xmit URB err=-32`, replug that CANable's **USB**
   plug, then run `sudo ip link set canX up type can bitrate 1000000`.
4. **Check the leaders.** Leader ports are set in
   `~/blupe-evals/config/star102_leader_ports.json` (left/right USB socket paths).
   With the bridge stopped, run:
   ```bash
   ~/star102-probe-venv/bin/python tools/check_leaders.py --seconds 10
   ```
5. **Start the bridge.** This doesn't move the arms.
   ```bash
   systemd-run --user --unit=abc-bridge --property=Nice=0 --working-directory=$HOME/blupe-evals \
     /usr/bin/taskset -c 3-5 $HOME/i2rt/.venv/bin/python scripts/serve_star102_lerobot.py \
     --physical --port 8114 --web-port 8113
   ```
   Its web page (port 8113) has **Park at zero and power off**. If a fault is
   latched, clear it with the bridge's `clear_fault` method.

## Control panel

```bash
systemd-run --user --unit=teleop-panel /usr/bin/python3 $HOME/robohack/teleop/control_panel.py
```

Forward port 8130 to your laptop and open http://localhost:8130. Between episodes:

- **Go to zero, keep power on**: the bridge's guarded `reference_pose` move to the station's
  saved reference (every joint within ~1° of zero, grippers open). It's slow (≤ ~6°/s), the
  whole path is checked before moving, and the arms hold with torque on afterwards. Pose the
  leaders to match, then start the next episode.
- **Park at zero + power off**: guarded ramp to zero, then torque off.
- **Clear fault**: clears a latched bridge fault.

There's no software stop for a move in progress: keep someone at the emergency stop.

## Smooth mode (recommended)

With the stock bridge, the leaders are read ~20 times a second, but commands go out ~27 times a
second. A third to half of the commands repeat the last target and then jump, which feels like a
staircase. Smooth mode reads the leaders back to back (~40–50 Hz):

1. Park the arms: **Park at zero + power off** on the control panel (port 8130).
2. Run `./start_bridge.sh smooth`. It prints the measured leader read rate.
   If it says the leaders aren't being read, replug both leader USB cables and rerun.
3. Optional, frees ~1.3 CPU cores: `tools/quiet_station.sh stop` (`start` to resume).

Then record with the smooth variant, which saves to `episodes_smooth/` so the data stays
separate:

```bash
./collect_episode_smooth.sh "press the red button" 20 10
```

After each episode it **returns both arms to zero** (power stays on) with the guarded `reference_pose`
move: a 3 s countdown first (Ctrl-C skips it), it clears a timing fault from the episode, and it
doesn't move if an arm hit a workspace limit (Park instead). Add `nohome` as a 4th argument to skip
it. Pose the leaders to the zero pose before the next episode. It refuses to run unless the bridge is the smooth one. `./start_bridge.sh normal` goes back to
stock behavior (use `collect_episode.sh` then). Episodes recorded in different modes move
differently; keep one mode per dataset if you can.

## Collect an episode

```bash
./collect_episode.sh "sort industrial parts into bins" 60 10            # direct mode (default)
./collect_episode.sh "sort industrial parts into bins" 60 10 capped     # 20 deg/s capped mode
```

**Control modes.** `direct` (default) runs `follow_direct.py`: the bridge's direct-follow
mode at 30 Hz with no 20°/s speed cap, the same mode the station's ABC attended recorder
uses. Joint limits, workspace projection, swept collision checks, the 15° tracking-error
stop and leader/feedback expiry all stay on. The arm moves as fast as your hand, so move
smoothly. `capped` runs the station's `record_star102_lerobot.py --no-cameras` (~12 Hz,
20°/s cap, noticeably laggy). Don't mix modes within one task's dataset.

Don't record from the bridge web page's **Record + engage** button. It captures cameras
inside the control loop (~9.6 Hz), drops most frames, and often stops with
`Leader target expired before dispatch`.

The arguments are the **task description**, the **length in seconds** (up to 290 in
capped mode, 600 in direct), the **camera rate in Hz** (1–15) and the **mode** (`direct`
or `capped`). The script loads for about 25 seconds,
counting up, then prints:

```
>>> READY: arms are following the leaders. Recording for 60s (Ctrl-C to stop early).
```

Only move the leaders after that line appears. Ctrl-C ends the episode early, and
the arms then hold their position. At the end, the script prints the control rate
and camera counts.

- Pose the leaders like the arms before each run, and keep someone at the
  emergency stop.
- The task description is saved as every frame's LeRobot `task` and is the
  language label for training. Use the **same wording** for every episode of a task.
- At the end of a session, use **Park at zero and power off** on the bridge page.

## Episode format

Each episode is saved to `episodes/<task>/ep_<date_time>/`, where `<task>` is the task
description in lowercase with spaces as underscores (for example `episodes/press_the_red_button/`):

| Path | Contents |
|---|---|
| `control/` (direct mode) | `control.jsonl` at 30 Hz: one row per tick with `t` (Jetson monotonic), `observation` and `action` (14 named values each), plus `provenance.json` and the `teleop_session.json` receipt |
| `control/` (capped mode) | LeRobot dataset, 20 Hz target (~12 Hz achieved on this Jetson): `observation.state` (follower) and `action` (accepted motor command), 14 values each (left joints 1–6, right joints 1–6, left gripper, right gripper; radians, grippers 0 = closed to 1 = open), plus `observation.elapsed_s` and `task` |
| `control/teleop_session.json` | Run receipt: outcome, control_fps, max control interval, errors |
| `log/cams/<top,left,right>/*.jpg` | Original camera JPEGs at the logger rate |
| `log/cams.jsonl` | One row per image: save time, role, file, `capture_monotonic`, relay sequence |
| `log/state.jsonl` | Follower joints, grippers and drive state from the bridge's `status` |
| `log/meta.json` | Task, rate, start and end, counts, errors |
| `<task>/ep_<date_time>.logger.txt` | Logger progress output |

`log/` timestamps are `time.monotonic()` on the Jetson, the same clock as the
camera relay's `X-Capture-Monotonic`. Merge by timestamp when converting for
training.

## Known issues

- **After any stop, the bridge latches the fault** and refuses new sessions.
  `collect_episode.sh` (direct mode) clears it automatically when you start the next episode
  and prints `Re-armed: cleared previous fault: ...`. If the fault says an arm is outside its
  workspace, it refuses instead: Park at zero first. `tools/clear_fault.py` clears manually.
- **Capped mode's control rate is ~12 Hz, not 20.** The longest gap between commands seen
  so far is 237 ms, close to the bridge's 250 ms stall limit. If runs stop with
  `LeRobot input stalled`, lower the camera rate (`5`) to reduce load.
- **CH340 leader adapters freeze when a port is reopened.** The kernel logs
  `failed to send control message: -110` and the port fails with
  `Input/output error`. Replug that leader's USB cable. The bridge opens the
  leaders once and keeps them open, so this mainly affects restarts and checks.
- **The ABC attended recorder fails its camera check on this Jetson.** It rejects
  frames older than 250 ms, and the relay occasionally serves frames 260–270 ms
  old. That's why we use the separate logger.
- **The logger must only call the bridge's `status` method.** The bridge's
  `leader` method has side effects in direct-follow mode: it starts the command
  stream and can hold the arms.

## Optional: top camera without depth

`config/camera_top_rgb_only.conf` turns off depth processing for the top camera,
like the two wrist cameras, which makes its frames fresher (median 143 → 110 ms).
It's installed under `/run`, so it goes away on reboot. Install steps are in the
file.

## Provenance

**Created in this repo:** everything in this folder (see Layout).

**Used from the station's Jetson** (the station owner's code, not in this repo):

| Component | Path on the Jetson | Role |
|---|---|---|
| Teleop bridge | `~/blupe-evals/scripts/serve_star102_lerobot.py`, `YAM_control/lerobot_bridge.py`, `scripts/star102_yam_test.py` | Owns the motors. Joint limits, workspace and collision checks, tracking-error stop, input freshness |
| Leader reader | `~/blupe-evals/scripts/stream_star102.py`, `YAM_control/leader_input.py` | Reads the STAR102 servos |
| Leader port config | `~/blupe-evals/config/star102_leader_ports.json` | Left/right USB socket paths and calibration references |
| Control recorder | `~/blupe-evals/scripts/record_star102_lerobot.py` + `~/lerobot-star102-yam` | Drives leader → follower and writes the LeRobot dataset |
| Camera relay | `~/blupe-evals/YAM_control/camera_relay.py` (`yam-playground-cameras.service`) | Serves `/<id>/snapshot.jpg` on port 8089 (16 = top, 10 = left wrist, 4 = right wrist) |
| Motor SDK | `~/i2rt` (i2rt) and the native CAN driver | YAM motor control |
| Leader SDK | `fashionstar_uart_sdk` | STAR102 servo protocol |

**Open source, used but not modified:**
[LeRobot](https://github.com/huggingface/lerobot) for the dataset format, and
[amazon-far/abc](https://github.com/amazon-far/abc) as the intended training stack
(ABC-DiT/VLA pretrained on ABC-130k). The station's ABC attended recorder
(`~/abc-teleop-trial`) was tried and isn't used, because of its camera check.

## Station changes made on 2026-12-13

- `~/blupe-evals/config/star102_leader_ports.json`: left/right set to the current
  sockets (`usb-0:2.3.3` left, `usb-0:2.3.4` right), confirmed by unplugging only
  the left leader. The original is saved as `star102_leader_ports.json.bak-20261213-125954`.
- The camera drop-in above, installed in `/run` (temporary).
- `abc-bridge` and `abc-ui` started as transient user units. Stop them with
  `systemctl --user stop abc-bridge abc-ui`, then restart the BluPe services as
  the station owner normally does.

#!/bin/bash
# One teleop episode on the Jetson:
#   control: STAR102 leaders -> YAM followers through the station's guarded bridge.
#            mode "direct" (default): follow_direct.py, 30 Hz, no 20 deg/s speed cap
#            mode "capped": the station's record_star102_lerobot.py --no-cameras (20 deg/s cap, ~12 Hz)
#   logging: episode_logger.py (this folder), read-only, 3 cameras + follower state
# Ctrl-C ends both. The arms hold position afterwards (no torque-off).
#
# Usage: ./collect_episode.sh "task description" [seconds=120] [camera_hz=10] [direct|capped]
# Don't mix modes within one task's dataset: the motion speed differs.
# Env overrides: STATION_REPO (default ~/blupe-evals), LEROBOT_PY (default the lelab-py312 env),
#                EPISODES_DIR (default ./episodes next to this script)
set -u
TASK=${1:?usage: collect_episode.sh "task" [seconds] [camera_hz] [direct|capped]}
SECS=${2:-120}
HZ=${3:-10}
MODE=${4:-direct}
case "$MODE" in direct|capped) ;; *) echo "mode must be direct or capped" >&2; exit 2 ;; esac
[[ "$SECS" =~ ^[0-9]+$ ]] || { echo "seconds must be a whole number, got '$SECS'" >&2; exit 2; }
[[ "$HZ" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "camera_hz must be a number (1-15), got '$HZ'" >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
STATION_REPO=${STATION_REPO:-$HOME/blupe-evals}
LEROBOT_PY=${LEROBOT_PY:-$HOME/miniforge3/envs/lelab-py312/bin/python}
EPISODES_DIR=${EPISODES_DIR:-$HERE/episodes}
# Group episodes by task: "press the red button" -> episodes/press_the_red_button/ep_<date_time>
SLUG=$(printf '%s' "$TASK" | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '_' | sed 's/^_*//; s/_*$//' | cut -c1-60)
TASK_DIR=$EPISODES_DIR/${SLUG:-untitled}
EP=$TASK_DIR/ep_$(date +%Y%m%d_%H%M%S)
mkdir -p "$TASK_DIR"
echo "Episode: $EP  (mode: $MODE)"
echo "Starting control. Wait for '>>> READY' before moving the leaders. Ctrl-C to stop."

# Logger on the media CPUs (0-2) at lower priority than control. Starts first so it
# is already running when the arms engage.
taskset -c 0-2 nice -n 5 /usr/bin/python3 "$HERE/episode_logger.py" \
  --out "$EP/log" --hz "$HZ" --seconds $((SECS + 60)) --task "$TASK" > "$EP.logger.txt" 2>&1 &
LOGGER=$!

# Announce engagement: the recorder rewrites control/teleop_session.json every 0.5 s and its
# outcome becomes "following" once the arms follow the leaders.
(
  RECEIPT="$EP/control/teleop_session.json"; T0=$(date +%s)
  while sleep 0.5; do
    OUT=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('outcome',''))" "$RECEIPT" 2>/dev/null)
    case "$OUT" in
      following) echo; echo ">>> READY: arms are following the leaders. Recording for ${SECS}s (Ctrl-C to stop early)."; break ;;
      interrupted*|completed) break ;;
    esac
    echo -ne "\r... loading $(( $(date +%s) - T0 ))s"
  done
) &
WATCH=$!

cleanup() { kill "$WATCH" 2>/dev/null; kill -TERM "$LOGGER" 2>/dev/null; wait "$LOGGER" 2>/dev/null; }
trap cleanup EXIT

if [ "$MODE" = direct ]; then
  # Same CPUs as the bridge (3-5), away from the camera relay and logger (0-2).
  taskset -c 3-5 /usr/bin/python3 "$HERE/follow_direct.py" --out "$EP/control" --seconds "$SECS" --task "$TASK"
else
  (cd "$STATION_REPO" && "$LEROBOT_PY" scripts/record_star102_lerobot.py \
    --physical --no-cameras --fps 20 --seconds "$SECS" --task "$TASK" --root "$EP/control")
fi
RC=$?
cleanup; trap - EXIT
echo "--- control exit code $RC"
python3 -c "import json,sys;r=json.load(open(sys.argv[1]));print('control:',{k:r.get(k) for k in ('outcome','control_steps','control_fps','max_control_interval_s')})" "$EP/control/teleop_session.json" 2>/dev/null
echo "cameras: $(tail -1 "$EP.logger.txt")"
echo "Saved: $EP  (control/ = state+action, log/ = cameras + state)"

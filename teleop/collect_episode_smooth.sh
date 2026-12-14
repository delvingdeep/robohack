#!/bin/bash
# SMOOTH variant of collect_episode.sh (the original is unchanged).
#   - requires the bridge to be running in smooth mode (./start_bridge.sh smooth):
#     leader read ~40-50 Hz instead of ~20 Hz, so 30 Hz commands stop repeating stale targets
#   - control: follow_direct.py (30 Hz direct follow), same as the default mode
#   - cameras: camera_logger.py, which never calls the bridge (no lock contention with control);
#     arm state comes from control/control.jsonl at ~30 Hz
#   - saves to episodes_smooth/ so smooth data stays separate from the earlier episodes
#   - after the episode, returns both arms to zero (power stays on) with the bridge's guarded
#     reference_pose move: 3 s countdown first (Ctrl-C skips it); skipped if an arm hit a workspace limit
# Ctrl-C ends the episode; the arms hold position until the return-to-zero move.
#
# Usage: ./collect_episode_smooth.sh "task description" [seconds=20] [camera_hz=10] [home|nohome]
set -u
TASK=${1:?usage: collect_episode_smooth.sh "task" [seconds] [camera_hz] [home|nohome]}
SECS=${2:-20}
HZ=${3:-10}
HOME_AFTER=${4:-home}
case "$HOME_AFTER" in home|nohome) ;; *) echo "4th argument must be home or nohome" >&2; exit 2 ;; esac
[[ "$SECS" =~ ^[0-9]+$ ]] || { echo "seconds must be a whole number, got '$SECS'" >&2; exit 2; }
[[ "$HZ" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "camera_hz must be a number (1-15), got '$HZ'" >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)

# The bridge must be the smooth one: its environment carries our startup hook.
BRIDGE=$(pgrep -f "serve_star102_lerobot.py --physical" | head -1)
if [ -z "$BRIDGE" ] || ! tr '\0' '\n' < "/proc/$BRIDGE/environ" 2>/dev/null | grep -q "^PYTHONPATH=$HERE/smooth"; then
  echo "The bridge is not running in smooth mode." >&2
  echo "Park the arms (control panel, port 8130), then run: ./start_bridge.sh smooth" >&2
  exit 1
fi

EPISODES_DIR=${EPISODES_DIR:-$HERE/episodes_smooth}
SLUG=$(printf '%s' "$TASK" | tr '[:upper:]' '[:lower:]' | tr -cs 'a-z0-9' '_' | sed 's/^_*//; s/_*$//' | cut -c1-60)
TASK_DIR=$EPISODES_DIR/${SLUG:-untitled}
EP=$TASK_DIR/ep_$(date +%Y%m%d_%H%M%S)
mkdir -p "$TASK_DIR"
echo "Episode: $EP  (smooth mode)"
echo "Starting control. Wait for '>>> READY' before moving the leaders. Ctrl-C to stop."

taskset -c 0-2 nice -n 5 /usr/bin/python3 "$HERE/camera_logger.py" \
  --out "$EP/log" --hz "$HZ" --seconds $((SECS + 60)) --task "$TASK" > "$EP.logger.txt" 2>&1 &
LOGGER=$!

(
  RECEIPT="$EP/control/teleop_session.json"; T0=$(date +%s)
  while sleep 0.5; do
    OUT=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('outcome',''))" "$RECEIPT" 2>/dev/null)
    case "$OUT" in
      following) echo; echo ">>> READY: arms are following the leaders. Recording for ${SECS}s (Ctrl-C to stop early)."; break ;;
      interrupted*|completed) break ;;
    esac
    echo -ne "\r... starting $(( $(date +%s) - T0 ))s"
  done
) &
WATCH=$!

cleanup() { kill "$WATCH" 2>/dev/null; kill -TERM "$LOGGER" 2>/dev/null; wait "$LOGGER" 2>/dev/null; }
trap cleanup EXIT

taskset -c 3-5 /usr/bin/python3 "$HERE/follow_direct.py" --out "$EP/control" --seconds "$SECS" --task "$TASK"
RC=$?
cleanup; trap - EXIT
echo "--- control exit code $RC"
python3 -c "import json,sys;r=json.load(open(sys.argv[1]));print('control:',{k:r.get(k) for k in ('outcome','control_steps','control_fps','max_control_interval_s','gaps_over_100ms')})" "$EP/control/teleop_session.json" 2>/dev/null
echo "cameras: $(tail -1 "$EP.logger.txt")"
echo "Saved: $EP"

[ "$HOME_AFTER" = home ] || exit 0
OUTCOME=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('outcome',''))" "$EP/control/teleop_session.json" 2>/dev/null)
if [[ "$OUTCOME" == *outside_workspace* ]]; then
  echo ">>> Not returning to zero: an arm is outside its workspace. Use 'Park at zero + power off' on the control panel (port 8130)."
  exit 0
fi
trap 'echo; echo ">>> Return to zero skipped."; exit 0' INT
for i in 3 2 1; do echo -ne "\r>>> Returning both arms to zero in ${i}s (Ctrl-C to skip)... "; sleep 1; done
trap - INT
echo; echo ">>> Moving to zero (slow, power stays on). Emergency stop is the only way to halt this move."
python3 - <<'PY2'
import json, math, socket
def call(method, timeout=10):
    s = socket.create_connection(('127.0.0.1', 8114), timeout=timeout)
    try:
        f = s.makefile('rw'); f.write(json.dumps({'method': method}) + '\n'); f.flush()
        return json.loads(f.readline())
    finally:
        s.close()
fault = call('status').get('result', {}).get('bridge_error')
if fault:
    if 'outside_workspace' in str(fault):
        print('>>> Not moving: ' + str(fault)[:120] + ' -> use Park at zero on the control panel.'); raise SystemExit
    call('clear_fault'); print('>>> Cleared fault from the episode: ' + str(fault)[:100])
r = call('reference_pose', timeout=300)
if 'error' in r:
    print('>>> Return to zero FAILED: ' + r['error'][:200]); print('>>> Use Park at zero on the control panel (port 8130).')
else:
    print('>>> At zero, holding with power on (max error %.1f deg). Pose the leaders to match before the next episode.' % math.degrees(r['result'].get('max_error_rad', 0)))
PY2

#!/bin/bash
# (Re)start the station's teleop bridge as the user unit `abc-bridge`.
#   ./start_bridge.sh smooth   leader read ~40-50 Hz (smooth/sitecustomize.py), less staircase motion
#   ./start_bridge.sh normal   stock leader read ~20 Hz
# Starting the bridge does not move the arms. Restarting it while the arms are powered
# could let them drop, so this refuses unless the drives are DISABLED (parked or never enabled).
# Env: STATION_REPO (default ~/blupe-evals), LEADER_POLL_PERIOD_S (smooth mode, default 0.02)
set -u
MODE=${1:-smooth}
case "$MODE" in smooth|normal) ;; *) echo "usage: $0 [smooth|normal]" >&2; exit 2 ;; esac
HERE=$(cd "$(dirname "$0")" && pwd)
STATION_REPO=${STATION_REPO:-$HOME/blupe-evals}

if pgrep -f "follow_direct.py|record_star102_lerobot.py" >/dev/null; then
  echo "A teleop episode is running. Stop it (Ctrl-C) first." >&2; exit 1
fi

status() { python3 - "$@" <<'PY'
import json, socket, sys
try:
    s = socket.create_connection(('127.0.0.1', 8114), timeout=3)
    f = s.makefile('rw'); f.write('{"method":"status"}\n'); f.flush()
    r = json.loads(f.readline())['result']
    li = r.get('leader_input') or {}
    print(r.get('drives_state'), r.get('torque_off_verified'), r.get('leader_fresh'), li.get('valid_polls', 0), li.get('invalid_polls', 0))
except Exception:
    print('UNREACHABLE')
PY
}

read -r DRIVES TORQUE_OFF _ <<<"$(status)"
# DISABLED = this bridge is not powering the motors (parked, or never enabled since start).
if [ "$DRIVES" != UNREACHABLE ] && [ "$DRIVES" != DISABLED ]; then
  echo "Arms are powered (drives=$DRIVES). Park them first: 'Park at zero + power off' on the control panel (port 8130)." >&2
  exit 1
fi

echo "Restarting bridge in $MODE mode..."
systemctl --user stop abc-bridge 2>/dev/null
systemctl --user reset-failed abc-bridge 2>/dev/null
ENV_ARGS=()
if [ "$MODE" = smooth ]; then
  ENV_ARGS=(--setenv=PYTHONPATH="$HERE/smooth" --setenv=STATION_REPO="$STATION_REPO"
            --setenv=LEADER_POLL_PERIOD_S="${LEADER_POLL_PERIOD_S:-0.02}")
fi
systemd-run --user --unit=abc-bridge --property=Nice=0 --working-directory="$STATION_REPO" "${ENV_ARGS[@]}" \
  /usr/bin/taskset -c 3-5 "$HOME/i2rt/.venv/bin/python" scripts/serve_star102_lerobot.py \
  --physical --port 8114 --web-port 8113 || exit 1

for _ in $(seq 1 40); do ss -ltnH "sport = :8114" | grep -q . && break; sleep 0.5; done
sleep 2
read -r _ _ FRESH V0 B0 <<<"$(status)"
sleep 4
read -r DRIVES _ FRESH V1 B1 <<<"$(status)"
if [ "$DRIVES" = UNREACHABLE ] || [ -z "${V1:-}" ]; then
  echo "Bridge did not come up. Check: journalctl --user -u abc-bridge" >&2; exit 1
fi
RATE=$(python3 -c "print(round(($V1-$V0)/4,1))")
echo "Bridge up ($MODE). Leader reads: ${RATE}/s (valid), bad reads in window: $((B1-B0)), leaders fresh: $FRESH"
if [ "$FRESH" != True ] || [ "${V1}" = "${V0}" ]; then
  echo "Leaders are NOT being read (USB adapter froze on reopen?). Recent leader USB errors:" >&2
  journalctl -k --no-pager --since "-2min" | grep -E -- "-110" | sed -E "s/.*usb (1-[0-9.]+).*/  socket \1/" | sort -u >&2
  echo "Replug that leader's USB cable (2.3.3 = left, 2.3.4 = right), then rerun this script." >&2; exit 1
fi
if [ "$MODE" = smooth ]; then SCRIPT=collect_episode_smooth.sh; else SCRIPT=collect_episode.sh; fi
echo "Ready: start an episode with ./$SCRIPT \"press the red button\" 20 10"

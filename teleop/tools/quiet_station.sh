#!/bin/bash
# Pause / resume station services that teleop collection doesn't need, to free CPU.
#   ./quiet_station.sh stop    pause the HD video stream to the cloud (~1 core) and the observer camera (~1/3 core)
#   ./quiet_station.sh start   resume them (they also come back on reboot)
#   ./quiet_station.sh status
# These belong to the station owner's BluPe setup; only pause them while BluPe is offline.
set -u
SERVICES=(yam-synchronized-hd-video yam-observer-camera)
case "${1:-status}" in
  stop)   systemctl --user stop "${SERVICES[@]}" ;;
  start)  systemctl --user start "${SERVICES[@]}" ;;
  status) ;;
  *) echo "usage: $0 [stop|start|status]" >&2; exit 2 ;;
esac
for s in "${SERVICES[@]}"; do printf '%-28s %s\n' "$s" "$(systemctl --user is-active "$s")"; done

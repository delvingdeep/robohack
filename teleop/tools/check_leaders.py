#!/usr/bin/env python3
"""Read-only STAR102 leader check: opens each leader port ONCE and streams angles.

Prints, per USB socket, the start pose and how far each joint moved during the
window. Use it to confirm both leaders answer, and to tell left from right
(move only one leader while it runs).

The CH340 adapters can freeze (kernel: "failed to ... control message: -110")
when a port is closed and quickly reopened. This script opens each port once.
If a port fails with "Input/output error", replug that leader's USB cable.

Run on the Jetson with the station's leader-reader environment, e.g.
  ~/star102-probe-venv/bin/python check_leaders.py --seconds 20
"""
import argparse, contextlib, glob, math, os, sys, time
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--seconds', type=float, default=20)
p.add_argument('--station-repo', type=Path, default=Path.home() / 'blupe-evals')
a = p.parse_args()
sys.path.insert(0, str(a.station_repo))
import serial  # noqa: E402
import fashionstar_uart_sdk as sdk  # noqa: E402
from YAM_control.leader_input import bound_monitor_poll  # noqa: E402

ports = sorted(glob.glob('/dev/serial/by-path/*-port0'))
if not ports:
    sys.exit('No USB serial ports found under /dev/serial/by-path')
with contextlib.ExitStack() as st:
    mgr = {}
    for dev in ports:
        s = st.enter_context(serial.Serial(dev, 1000000, timeout=0, exclusive=True))
        mgr[dev] = sdk.UartServoManager(s, srv_num=8)
        bound_monitor_poll(mgr[dev], .01)
    lo = {d: [1e9] * 7 for d in ports}; hi = {d: [-1e9] * 7 for d in ports}; first = {}
    end = time.time() + a.seconds
    while time.time() < end:
        for d, m in mgr.items():
            for i in range(7):
                m.servos[i].angle_monitor = None
            m.send_sync_servo_monitor(list(range(7)), realtime=True)
            v = [m.servos[i].angle_monitor for i in range(7)]
            if all(isinstance(x, (int, float)) and math.isfinite(x) for x in v):
                first.setdefault(d, v)
                lo[d] = [min(x, y) for x, y in zip(lo[d], v)]; hi[d] = [max(x, y) for x, y in zip(hi[d], v)]
        time.sleep(.05)
for d in ports:
    name = os.path.basename(d)
    if d not in first:
        print(name, 'NO DATA (leader unpowered or adapter frozen)'); continue
    span = [round(h - l, 1) for l, h in zip(lo[d], hi[d])]
    print(name, 'start', [round(x, 1) for x in first[d]], 'moved(deg)', span, 'total', round(sum(span), 1))

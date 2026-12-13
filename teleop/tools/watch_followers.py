#!/usr/bin/env python3
"""Live follower joint display, for lining the arms up with the leaders.

Reads ONLY the bridge's side-effect-free `status` call (127.0.0.1:8114) twice a
second and prints each follower joint in degrees, marking joints within
--tolerance of the target pose (default: zero, the pose Andrew's leader
calibration is matched to). Never sends commands. Ctrl-C to quit.

Usage on the Jetson:  python3 watch_followers.py [--tolerance 3]
"""
import argparse, json, math, socket, sys, time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--tolerance', type=float, default=3.0, help='degrees counted as aligned')
p.add_argument('--port', type=int, default=8114)
a = p.parse_args()


def status():
    s = socket.create_connection(('127.0.0.1', a.port), timeout=2)
    try:
        f = s.makefile('rw'); f.write(json.dumps({'method': 'status'}) + '\n'); f.flush()
        r = json.loads(f.readline())
    finally:
        s.close()
    if 'error' in r:
        raise RuntimeError(r['error'])
    return r['result']


tty = sys.stdout.isatty()
while True:
    try:
        st = status()
        q = st.get('joints_rad') or []
        g = st.get('grippers') or []
        lines = [time.strftime('%H:%M:%S') + f"  drives={st.get('drives_state')}  (target: 0 deg, ok within {a.tolerance:g} deg)"]
        for side, off, gi in (('LEFT ', 0, 0), ('RIGHT', 6, 1)):
            cells = []
            for j in range(6):
                d = math.degrees(q[off + j]) if len(q) == 12 else float('nan')
                mark = 'ok' if abs(d) <= a.tolerance else ('<-' if d > 0 else '->')
                cells.append(f'j{j + 1} {d:+6.1f} {mark}')
            grip = f'grip {g[gi]:.2f}' if len(g) == 2 else 'grip ?'
            done = len(q) == 12 and all(abs(math.degrees(x)) <= a.tolerance for x in q[off:off + 6])
            lines.append(f"{side} " + ' | '.join(cells) + f' | {grip}' + ('   ALIGNED' if done else ''))
        out = '\n'.join(lines)
        print(('\033[H\033[J' + out) if tty else out, flush=True)
    except KeyboardInterrupt:
        break
    except Exception as e:
        print('bridge not reachable:', e, flush=True)
    try:
        time.sleep(.5)
    except KeyboardInterrupt:
        break

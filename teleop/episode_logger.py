#!/usr/bin/env python3
"""Read-only episode logger: 3 camera JPEGs + follower/leader state at a fixed rate.

Runs beside the control process and never sends commands. It only uses the
camera relay (127.0.0.1:8089) and the bridge's side-effect-free `status` call
(127.0.0.1:8114). Actions (accepted motor commands) are in the control run's dataset. All timestamps are time.monotonic() on this Jetson, the same
clock as the relay's X-Capture-Monotonic header.

Output (in --out):
  cams/<role>/<n:06d>.jpg   original relay JPEG bytes
  cams.jsonl                one row per saved image: t, role, file, capture_monotonic, relay_sequence
  state.jsonl               one row per tick: t, joints_rad[12], grippers[2], drives_state
  meta.json                 task, rate, start/end, counts, errors
"""
import argparse, http.client, json, os, signal, socket, threading, time
from pathlib import Path

CAMS = {'top': 16, 'left': 10, 'right': 4}


def bridge_call(method, port=8114, timeout=1.0):
    s = socket.create_connection(('127.0.0.1', port), timeout=timeout)
    try:
        f = s.makefile('rw')
        f.write(json.dumps({'method': method}) + '\n'); f.flush()
        r = json.loads(f.readline())
    finally:
        s.close()
    if 'error' in r:
        raise RuntimeError(r['error'])
    return r['result']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--hz', type=float, default=10)
    p.add_argument('--seconds', type=float, default=300)
    p.add_argument('--task', default='')
    a = p.parse_args()
    if not 1 <= a.hz <= 15:
        p.error('Use 1-15 Hz')
    a.out.mkdir(parents=True, exist_ok=False)
    for role in CAMS:
        (a.out / 'cams' / role).mkdir(parents=True)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    period = 1 / a.hz
    lock = threading.Lock()
    counts = {'state': 0, 'state_errors': 0, **{r: 0 for r in CAMS}, **{r + '_errors': 0 for r in CAMS}}
    last_err = {}
    cams_f = open(a.out / 'cams.jsonl', 'a', buffering=1)
    state_f = open(a.out / 'state.jsonl', 'a', buffering=1)
    start = time.monotonic()
    meta = {'task': a.task, 'hz': a.hz, 'start_monotonic': start, 'start_wall': time.time(), 'cameras': CAMS,
            'joint_units': 'radians', 'gripper_units': 'normalized_0_closed_1_open'}

    def camera_loop(role):
        conn = http.client.HTTPConnection('127.0.0.1', 8089, timeout=1)
        last_seq, n = None, 0
        nxt = time.monotonic()
        while not stop.is_set() and time.monotonic() - start < a.seconds:
            try:
                conn.request('GET', f'/{CAMS[role]}/snapshot.jpg')
                r = conn.getresponse(); body = r.read()
                if r.status != 200:
                    raise RuntimeError(f'HTTP {r.status}')
                seq = int(r.headers['X-Frame-Sequence']); cap = float(r.headers['X-Capture-Monotonic'])
                if seq != last_seq and body[:2] == b'\xff\xd8':
                    name = f'{n:06d}.jpg'
                    (a.out / 'cams' / role / name).write_bytes(body)
                    cams_f.write(json.dumps({'t': time.monotonic(), 'role': role, 'file': f'cams/{role}/{name}',
                                             'capture_monotonic': cap, 'relay_sequence': seq}) + '\n')
                    last_seq, n = seq, n + 1
                    with lock: counts[role] += 1
            except Exception as e:
                with lock: counts[role + '_errors'] += 1; last_err[role] = str(e)[:200]
                conn.close(); conn = http.client.HTTPConnection('127.0.0.1', 8089, timeout=1)
            nxt += period
            time.sleep(max(0, nxt - time.monotonic()))

    def state_loop():
        nxt = time.monotonic()
        while not stop.is_set() and time.monotonic() - start < a.seconds:
            t = time.monotonic()
            try:
                # Only `status` is side-effect free. Never call `leader` here: in direct-follow
                # mode it starts the command stream and can hold the arms on timeout.
                st = bridge_call('status')
                state_f.write(json.dumps({'t': t, 't_done': time.monotonic(), 'joints_rad': st.get('joints_rad'),
                                          'grippers': st.get('grippers'), 'drives_state': st.get('drives_state')}) + '\n')
                with lock: counts['state'] += 1
            except Exception as e:
                with lock: counts['state_errors'] += 1; last_err['state'] = str(e)[:200]
            nxt += period
            time.sleep(max(0, nxt - time.monotonic()))

    threads = [threading.Thread(target=camera_loop, args=(r,), daemon=True) for r in CAMS]
    threads.append(threading.Thread(target=state_loop, daemon=True))
    for t in threads: t.start()
    print(json.dumps({'logging': str(a.out), 'hz': a.hz}), flush=True)
    while not stop.is_set() and any(t.is_alive() for t in threads):
        time.sleep(1)
        with lock:
            print(json.dumps({'elapsed_s': round(time.monotonic() - start, 1), **counts}), flush=True)
    stop.set()
    for t in threads: t.join(3)
    meta.update(end_monotonic=time.monotonic(), counts=counts, last_errors=last_err)
    meta['duration_s'] = meta['end_monotonic'] - start
    (a.out / 'meta.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps({'done': str(a.out), **counts}), flush=True)


if __name__ == '__main__':
    main()

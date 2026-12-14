#!/usr/bin/env python3
"""Cameras-only episode logger (used by collect_episode_smooth.sh).

Same camera output as episode_logger.py, but it never calls the bridge: the arm
state is already recorded at ~30 Hz in control/control.jsonl, and bridge `status`
calls take locks the control loop needs. Read-only: only the camera relay is used.

Output (in --out):
  cams/<role>/<n:06d>.jpg   original relay JPEG bytes
  cams.jsonl                one row per image: t, role, file, capture_monotonic, relay_sequence
  meta.json                 task, rate, start/end, counts, errors
"""
import argparse, http.client, json, signal, threading, time
from pathlib import Path

CAMS = {'top': 16, 'left': 10, 'right': 4}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--hz', type=float, default=10)
    p.add_argument('--seconds', type=float, default=300)
    p.add_argument('--task', default='')
    a = p.parse_args()
    if not 1 <= a.hz <= 15:
        p.error('Use 1-15 Hz')
    for role in CAMS:
        (a.out / 'cams' / role).mkdir(parents=True, exist_ok=False)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    lock = threading.Lock()
    counts = {**{r: 0 for r in CAMS}, **{r + '_errors': 0 for r in CAMS}}
    last_err = {}
    index = open(a.out / 'cams.jsonl', 'a', buffering=1)
    start = time.monotonic()
    meta = {'task': a.task, 'hz': a.hz, 'start_monotonic': start, 'start_wall': time.time(),
            'cameras': CAMS, 'state': 'in control/control.jsonl'}

    def loop(role):
        conn = http.client.HTTPConnection('127.0.0.1', 8089, timeout=1)
        last_seq, n, nxt = None, 0, time.monotonic()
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
                    index.write(json.dumps({'t': time.monotonic(), 'role': role, 'file': f'cams/{role}/{name}',
                                            'capture_monotonic': cap, 'relay_sequence': seq}) + '\n')
                    last_seq, n = seq, n + 1
                    with lock: counts[role] += 1
            except Exception as e:
                with lock: counts[role + '_errors'] += 1; last_err[role] = str(e)[:200]
                conn.close(); conn = http.client.HTTPConnection('127.0.0.1', 8089, timeout=1)
            nxt += 1 / a.hz
            time.sleep(max(0, nxt - time.monotonic()))

    threads = [threading.Thread(target=loop, args=(r,), daemon=True) for r in CAMS]
    for t in threads: t.start()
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

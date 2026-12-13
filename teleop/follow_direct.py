#!/usr/bin/env python3
"""Direct-follow teleop at 30 Hz through the station's guarded bridge.

Uses the bridge's own direct-follow mode (the same calls the station's ABC
attended recorder makes): connect(command_hz=30, direct_follow=True), then each
tick observation -> leader -> step on ONE persistent connection. Direct follow
removes the 20 deg/s joint speed cap; the bridge still enforces joint limits,
workspace projection, swept collision checks, the tracking-error stop, leader
and feedback expiry, and motor health. Nothing here talks to motors directly.

Writes (in --out):
  teleop_session.json  receipt; `outcome` is preparing -> following -> completed/interrupted: ...
  control.jsonl        one row per tick: t (Jetson monotonic), observation{14}, action{14 accepted command}
  provenance.json      bridge provenance at engage (mapping, leader/follower poses at engage)

Usage: python3 follow_direct.py --out DIR --seconds 60 [--task "..."]
Only stdlib is needed; run with the system python3.
"""
import argparse, json, math, signal, socket, time
from pathlib import Path

HZ = 30.0


class Bridge:
    """Line-delimited JSON client. The bridge ties session ownership to the
    connection, so every call of a session must use this one socket."""

    def __init__(self, port):
        self.sock = socket.create_connection(('127.0.0.1', port), timeout=5)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.f = self.sock.makefile('rw')

    def call(self, method, timeout=5, **kw):
        self.sock.settimeout(timeout)
        self.f.write(json.dumps(dict(method=method, **kw), allow_nan=False) + '\n')
        self.f.flush()
        r = json.loads(self.f.readline())
        if 'error' in r:
            raise RuntimeError(r['error'])
        return r['result']

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seconds', type=float, default=60)
    p.add_argument('--task', default='')
    p.add_argument('--port', type=int, default=8114)
    a = p.parse_args()
    if not 0 < a.seconds <= 600:
        p.error('Use 0-600 seconds')
    a.out.mkdir(parents=True, exist_ok=False)
    receipt = {'task': a.task, 'mode': 'direct_follow', 'command_hz': HZ, 'outcome': 'preparing',
               'joint_units': 'radians', 'gripper_units': 'normalized_0_closed_1_open',
               'action_semantics': 'accepted motor command', 'control_steps': 0}
    rpath = a.out / 'teleop_session.json'

    def save():
        tmp = rpath.with_suffix('.tmp')
        tmp.write_text(json.dumps(receipt, indent=2) + '\n')
        tmp.replace(rpath)

    save()
    stop = {'flag': False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    b = Bridge(a.port)
    engaged = False
    ticks, rpc = [], []
    rows = open(a.out / 'control.jsonl', 'w', buffering=1)
    try:
        st = b.call('status')
        if st.get('simulated'):
            raise RuntimeError('Bridge is in simulation mode')
        if st.get('bridge_error'):
            raise RuntimeError('Bridge fault is latched: ' + str(st['bridge_error'])
                               + ' (run tools/clear_fault.py; Park first if an arm is outside its workspace)')
        b.call('connect', timeout=120, command_hz=HZ, direct_follow=True)
        engaged = True
        prov = b.call('provenance')
        (a.out / 'provenance.json').write_text(json.dumps(prov, indent=2) + '\n')
        receipt['provenance_summary'] = {k: prov.get(k) for k in ('direct_follow', 'joint_speed_limit_deg_s', 'mapping_signs', 'mapping_gains')}
        receipt['outcome'] = 'following'
        save()
        start = time.monotonic()
        receipt['start_monotonic'] = start
        nxt = start
        last_save = start
        while not stop['flag'] and time.monotonic() - start < a.seconds:
            now = time.monotonic()
            if now < nxt:
                time.sleep(nxt - now)
            t0 = time.monotonic()
            obs = b.call('observation')
            act = b.call('leader')
            acc = b.call('step', action=act)
            t1 = time.monotonic()
            rpc.append(t1 - t0)
            ticks.append(t0)
            rows.write(json.dumps({'t': t0, 'observation': obs, 'action': acc}) + '\n')
            receipt['control_steps'] += 1
            # Absolute cadence; skip missed slots instead of bursting to catch up.
            nxt += 1 / HZ
            while nxt < time.monotonic() - 1 / (2 * HZ):
                nxt += 1 / HZ
            if t1 - last_save > .5:
                save(); last_save = t1
        receipt['outcome'] = 'completed' if not stop['flag'] else 'interrupted: operator stop'
    except Exception as exc:
        receipt['outcome'] = 'interrupted: ' + str(exc)[:500]
    finally:
        if engaged:
            try:
                b.call('hold', timeout=10)
                receipt['held'] = True
            except Exception as exc:
                receipt['held'] = False
                receipt['hold_error'] = str(exc)[:300]
        b.close()
        rows.close()
        if len(ticks) > 1:
            gaps = [y - x for x, y in zip(ticks, ticks[1:])]
            receipt['control_fps'] = (len(ticks) - 1) / (ticks[-1] - ticks[0])
            receipt['max_control_interval_s'] = max(gaps)
            receipt['p99_rpc_ms'] = sorted(rpc)[int(.99 * (len(rpc) - 1))] * 1000
        receipt['phase'] = 'finished'
        save()
        print(json.dumps({k: receipt.get(k) for k in ('outcome', 'control_steps', 'control_fps', 'max_control_interval_s')}), flush=True)


if __name__ == '__main__':
    main()

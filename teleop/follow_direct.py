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
import argparse, gc, json, math, queue, signal, socket, threading, time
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

    # All file I/O happens on this thread. The SD card can block for hundreds of ms,
    # and the bridge stops if the next command is more than 250 ms late.
    io_q = queue.Queue()

    def writer():
        with open(a.out / 'control.jsonl', 'w') as rows:
            while True:
                item = io_q.get()
                if item is None:
                    break
                if item == 'save':
                    save()
                else:
                    rows.write(item)
    io_thread = threading.Thread(target=writer, daemon=True)
    io_thread.start()
    save()
    stop = {'flag': False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    b = Bridge(a.port)
    engaged = False
    ticks, rpc = [], []
    try:
        st = b.call('status')
        if st.get('simulated'):
            raise RuntimeError('Bridge is in simulation mode')
        fault = st.get('bridge_error')
        if fault:
            # Starting an episode is the operator's explicit re-arm, so clear a fault left
            # by a previous run. Clearing can't fix an arm that is out of bounds: Park first.
            if 'outside_workspace' in str(fault):
                raise RuntimeError('An arm is outside its workspace: ' + str(fault)[:200]
                                   + ' -> click Park at zero on the bridge page (port 8113), re-align the leaders, then rerun')
            b.call('clear_fault', timeout=10)
            receipt['cleared_previous_fault'] = str(fault)[:500]
            print('Re-armed: cleared previous fault: ' + str(fault)[:160], flush=True)
        b.call('connect', timeout=120, command_hz=HZ, direct_follow=True)
        engaged = True
        prov = b.call('provenance')
        (a.out / 'provenance.json').write_text(json.dumps(prov, indent=2) + '\n')
        receipt['provenance_summary'] = {k: prov.get(k) for k in ('direct_follow', 'joint_speed_limit_deg_s', 'mapping_signs', 'mapping_gains')}
        receipt['outcome'] = 'following'
        io_q.put('save')
        start = time.monotonic()
        receipt['start_monotonic'] = start
        last_save = start
        gc.collect(); gc.disable()  # no collector pauses inside the control loop
        # No local sleep: `step` returns when the bridge's worker asks for the next
        # target, so the bridge paces this loop at command_hz.
        while not stop['flag'] and time.monotonic() - start < a.seconds:
            t0 = time.monotonic()
            obs = b.call('observation')
            act = b.call('leader')
            acc = b.call('step', action=act)
            t1 = time.monotonic()
            rpc.append(t1 - t0)
            ticks.append(t0)
            io_q.put(json.dumps({'t': t0, 'observation': obs, 'action': acc}) + '\n')
            receipt['control_steps'] += 1
            if t1 - last_save > .5:
                io_q.put('save'); last_save = t1
        receipt['outcome'] = 'completed' if not stop['flag'] else 'interrupted: operator stop'
    except Exception as exc:
        receipt['outcome'] = 'interrupted: ' + str(exc)[:500]
    finally:
        gc.enable()
        if engaged:
            try:
                b.call('hold', timeout=10)
                receipt['held'] = True
            except Exception as exc:
                receipt['held'] = False
                receipt['hold_error'] = str(exc)[:300]
        b.close()
        if len(ticks) > 1:
            gaps = [y - x for x, y in zip(ticks, ticks[1:])]
            receipt['control_fps'] = (len(ticks) - 1) / (ticks[-1] - ticks[0])
            receipt['max_control_interval_s'] = max(gaps)
            receipt['p99_rpc_ms'] = sorted(rpc)[int(.99 * (len(rpc) - 1))] * 1000
            receipt['gaps_over_100ms'] = sum(g > .1 for g in gaps)
        receipt['phase'] = 'finished'
        io_q.put('save'); io_q.put(None); io_thread.join(30)
        print(json.dumps({k: receipt.get(k) for k in ('outcome', 'control_steps', 'control_fps', 'max_control_interval_s', 'gaps_over_100ms')}), flush=True)


if __name__ == '__main__':
    main()

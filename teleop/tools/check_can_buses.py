#!/usr/bin/env python3
"""Check whether each YAM arm's CAN bus has powered motors on it.

Sends ONE empty frame to an unused ID (0x5A5) per bus. No motor acts on it, but
any powered node on the bus acknowledges it at the CAN protocol level. If the
frame is acknowledged, tx_packets increases; if nothing is powered (or the
adapter is stalled), tx_errors increases instead.

Arms are identified by CANable USB serial, the same way the station does.
Run on the Jetson: python3 check_can_buses.py
"""
import glob, os, socket, struct, subprocess, time

SERIALS = {'0022004433354B0332333837': 'RIGHT', '0014001133354B0432333837': 'LEFT'}


def stats(path):
    return [int(open(f'{path}/statistics/{n}').read()) for n in ('tx_errors', 'tx_packets')]


for path in sorted(glob.glob('/sys/class/net/can*')):
    name = os.path.basename(path)
    props = subprocess.run(['udevadm', 'info', '-q', 'property', '-p', path], capture_output=True, text=True).stdout
    role = next((r for s, r in SERIALS.items() if s in props), None)
    if role is None:
        continue
    if open(f'{path}/operstate').read().strip() != 'up':
        print(f'{name} {role}: interface DOWN (sudo ip link set {name} up type can bitrate 1000000)')
        continue
    s = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    s.bind((name,))
    before = stats(path)
    s.send(struct.pack('=IB3x8s', 0x5A5, 0, b'\0' * 8))
    time.sleep(.5)
    after = stats(path)
    s.close()
    ok = after[1] > before[1]
    print(f'{name} {role} follower: {"DETECTED" if ok else "NOT DETECTED (no ACK: power, CAN cable or stalled adapter)"}')

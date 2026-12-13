#!/usr/bin/env python3
"""Clear a latched bridge fault so a new teleop session can start.

After any safety stop the bridge refuses new sessions until this is called.
If the fault says an arm is outside its workspace, Park at zero first (bridge
page on port 8113); clearing alone won't help while the arm is out of bounds.
Usage on the Jetson: python3 clear_fault.py
"""
import json, socket


def call(method):
    s = socket.create_connection(('127.0.0.1', 8114), timeout=10)
    try:
        f = s.makefile('rw'); f.write(json.dumps({'method': method}) + '\n'); f.flush()
        return json.loads(f.readline())
    finally:
        s.close()


before = call('status').get('result', {}).get('bridge_error')
print('latched fault:', before or 'none')
print('clear_fault ->', call('clear_fault'))
after = call('status').get('result', {})
print('now: bridge_error =', after.get('bridge_error'), '| drives =', after.get('drives_state'))

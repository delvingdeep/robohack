#!/usr/bin/env python3
"""Small web control panel for the teleop station (run on the Jetson).

Buttons call only methods the station's guarded bridge already provides:
  - Go to zero, keep power on  -> bridge `reference_pose`: slow (<= ~6 deg/s), path checked
    before motion, tracking-checked during motion, then HOLDS with torque on. The pose is
    the station's saved reference: every joint within ~1 deg of zero, grippers open.
  - Park at zero + power off   -> bridge `park`: guarded ramp to zero, then torque off.
  - Clear fault                -> bridge `clear_fault`.
Live status shows drive state, any latched fault and both arms' joint angles.
Use these only between episodes (the bridge refuses them while teleop is engaged).
There is no software stop for a move in progress: use the emergency stop.

Usage on the Jetson:  python3 control_panel.py [--port 8130]
Then on your laptop:  ssh -L 8130:127.0.0.1:8130 <user>@<jetson-host>  and open http://localhost:8130
"""
import argparse, json, math, socket, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = '''<!doctype html><meta name="viewport" content="width=device-width"><title>Teleop control</title>
<style>body{font:17px system-ui;background:#111827;color:#e5e7eb;margin:28px;max-width:980px}
button{font:inherit;padding:14px 18px;margin:6px 8px 6px 0;border-radius:8px;border:0;cursor:pointer}
.zero{background:#2563eb;color:#fff}.park{background:#b45309;color:#fff}.clear{background:#374151;color:#fff}
button:disabled{opacity:.4;cursor:default}table{border-collapse:collapse;margin-top:12px}
td,th{padding:4px 10px;text-align:right;border-bottom:1px solid #374151}th{color:#9ca3af;font-weight:500}
.ok{color:#34d399}.far{color:#fbbf24}#msg{margin:12px 0;padding:10px;background:#1f2937;border-radius:8px;white-space:pre-wrap}
.warn{color:#fca5a5}</style>
<h2>Teleop control</h2>
<p>Use between episodes. Someone at the <b>emergency stop</b>: there is no software stop for a move in progress.</p>
<button class="zero" onclick="act('zero')">Go to zero &mdash; keep power on</button>
<button class="park" onclick="act('park')">Park at zero + power off</button>
<button class="clear" onclick="act('clear')">Clear fault</button>
<div id="msg">Loading&hellip;</div>
<div id="state"></div>
<table id="j"></table>
<script>
let busy=false;
async function act(a){
  const labels={zero:'Move both arms to zero and keep holding?',park:'Move both arms to zero and power off?',clear:'Clear the latched fault?'};
  if(!confirm(labels[a]+'\\nMake sure the path is clear and someone is at the emergency stop.'))return;
  const r=await fetch('/action',{method:'POST',headers:{'Content-Type':'application/json','X-Panel':'1'},body:JSON.stringify({action:a})});
  if(!r.ok)alert(await r.text());
}
async function tick(){
  try{
    const s=await(await fetch('/status')).json();
    busy=!!s.running;
    document.querySelectorAll('button').forEach(b=>b.disabled=busy);
    document.getElementById('msg').textContent=(s.running?'RUNNING: '+s.running+' ...\\n':'')+(s.last?('Last: '+s.last):'Ready');
    const b=s.bridge||{};
    document.getElementById('state').innerHTML='Drives: <b>'+b.drives_state+'</b> &middot; '+(b.state||'')+
      (b.bridge_error?'<div class="warn">Latched fault: '+b.bridge_error+'</div>':'');
    const q=b.joints_deg; let h='<tr><th></th>'+[1,2,3,4,5,6].map(i=>'<th>j'+i+'</th>').join('')+'<th>gripper</th></tr>';
    if(q){for(const [side,o,g] of [['left',0,0],['right',6,1]]){h+='<tr><th>'+side+'</th>'+q.slice(o,o+6).map(v=>'<td class="'+(Math.abs(v)<=3?'ok':'far')+'">'+v.toFixed(1)+'&deg;</td>').join('')+'<td>'+(b.grippers?b.grippers[g].toFixed(2):'?')+'</td></tr>'}}
    else h+='<tr><td colspan=8>joint angles unavailable (arms powered off)</td></tr>';
    document.getElementById('j').innerHTML=h;
  }catch(e){document.getElementById('msg').textContent='Panel not reachable'}
  setTimeout(tick,500)}
tick()</script>'''


def bridge(method, timeout=5, port=8114, **kw):
    s = socket.create_connection(('127.0.0.1', port), timeout=timeout)
    try:
        f = s.makefile('rw'); f.write(json.dumps(dict(method=method, **kw)) + '\n'); f.flush()
        r = json.loads(f.readline())
    finally:
        s.close()
    if 'error' in r:
        raise RuntimeError(r['error'])
    return r['result']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--port', type=int, default=8130)
    p.add_argument('--bridge-port', type=int, default=8114)
    a = p.parse_args()
    state = {'running': None, 'last': None}
    lock = threading.Lock()
    calls = {'zero': ('reference_pose', 'Go to zero (power on)', 300),
             'park': ('park', 'Park at zero + power off', 300),
             'clear': ('clear_fault', 'Clear fault', 10)}

    def run(action):
        method, label, timeout = calls[action]
        t = time.monotonic()
        try:
            res = bridge(method, timeout=timeout, port=a.bridge_port)
            if action == 'zero':
                msg = f"{label}: reached, holding with power on (max error {math.degrees(res.get('max_error_rad', 0)):.1f} deg)"
            else:
                msg = f'{label}: {res}'
        except Exception as e:
            msg = f'{label} FAILED: {e}'
        with lock:
            state['running'] = None
            state['last'] = time.strftime('%H:%M:%S ') + msg + f' ({time.monotonic() - t:.1f}s)'

    class H(BaseHTTPRequestHandler):
        def _send(self, code, body, kind='application/json'):
            self.send_response(code); self.send_header('Content-Type', kind)
            self.send_header('Cache-Control', 'no-store'); self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            if self.path == '/status':
                b = {}
                try:
                    st = bridge('status', port=a.bridge_port)
                    q = st.get('joints_rad')
                    b = {'drives_state': st.get('drives_state'), 'state': st.get('state'),
                         'bridge_error': st.get('bridge_error'), 'grippers': st.get('grippers'),
                         'joints_deg': [math.degrees(x) for x in q] if q else None}
                except Exception as e:
                    b = {'state': 'bridge not reachable: ' + str(e)}
                with lock:
                    self._send(200, json.dumps({**state, 'bridge': b}).encode())
            else:
                self._send(200, PAGE.encode(), 'text/html')

        def do_POST(self):
            try:
                if self.path != '/action' or self.headers.get('X-Panel') != '1':
                    raise ValueError('bad request')
                n = int(self.headers.get('Content-Length', '0'))
                action = json.loads(self.rfile.read(min(n, 1024)))['action']
                if action not in calls:
                    raise ValueError('unknown action')
                with lock:
                    if state['running']:
                        raise ValueError('Another action is running: ' + state['running'])
                    state['running'] = calls[action][1]
                threading.Thread(target=run, args=(action,), daemon=True).start()
                self._send(200, b'{}')
            except Exception as e:
                self._send(409, str(e).encode(), 'text/plain')

        def log_message(self, *args):
            pass

    print(f'Teleop control panel on http://127.0.0.1:{a.port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', a.port), H).serve_forever()


if __name__ == '__main__':
    main()

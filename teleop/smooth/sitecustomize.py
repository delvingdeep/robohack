"""Smooth-mode startup hook for the station bridge and its leader reader.

Python imports `sitecustomize` automatically at startup when this folder is on
PYTHONPATH. `start_bridge.sh smooth` starts the bridge with it; the bridge passes
its environment to the leader reader process (stream_star102.py), so both load
this file. It changes one thing: how long the leader reader waits between reads.

Stock: wait so each read cycle takes 50 ms (~20 Hz). The 30 Hz control loop then
reuses a leader sample on a third to half of its ticks and jumps on the next one,
which feels like a staircase. Smooth: LEADER_POLL_PERIOD_S (default 0.02 s), so a
read cycle (~18 ms for both leaders) runs back to back at ~40-50 Hz.

The station's files are not modified. Retry-after-bad-read timing (10 ms) is kept.
Start the bridge normally (`start_bridge.sh normal`) to go back to stock behavior.
"""
import os
import sys

STATION_REPO = os.environ.get('STATION_REPO', os.path.expanduser('~/blupe-evals'))
PERIOD = float(os.environ.get('LEADER_POLL_PERIOD_S', '0.02'))

if 0.005 <= PERIOD <= 0.05 and os.path.isdir(os.path.join(STATION_REPO, 'YAM_control')):
    try:
        if STATION_REPO not in sys.path:
            sys.path.append(STATION_REPO)
        import YAM_control.leader_input as _li

        def leader_poll_delay(duration, valid, _period=PERIOD):
            """Smooth-mode replacement: shorter wait between successful reads."""
            return max(0.0, (_period if valid else .01) - duration)

        _li.leader_poll_delay = leader_poll_delay
        os.environ['ROBOHACK_SMOOTH_LEADER_POLL_S'] = str(PERIOD)
    except Exception as exc:  # never break interpreter startup
        print(f'[robohack smooth] leader poll patch not applied: {exc}', file=sys.stderr)

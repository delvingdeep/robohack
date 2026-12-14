#!/usr/bin/env python3
"""Convert teleop episodes (teleop/collect_episode*.sh output) to a LeRobot dataset for openpi.

Run inside openpi's environment (it pins the LeRobot version openpi reads):
  cd ~/openpi && uv run python ~/robohack/training/pi05/convert_to_lerobot.py \
      --episodes ~/robohack-data/episodes --task-glob 'press_the_red_button*' \
      --prompt "press the red button" --repo-id local/yam_press_button --max-episodes 25

Per episode:
  - keeps only good episodes: control/control.jsonl exists (direct mode), outcome is an operator stop
    or completed, at least --min-seconds of control, all three cameras recorded
  - timeline = top-camera frames (~10 fps). For each top frame: nearest left/right wrist frames by
    capture time, and the control row nearest in time (state = measured follower, action = the
    accepted joint command at that moment)
  - reorders the 14 values to openpi's ALOHA layout:
      [left j1..j6, left gripper, right j1..j6, right gripper]  (radians; grippers 0 closed .. 1 open)
  - images: cam_high = top, cam_left_wrist = left, cam_right_wrist = right, resized to --size
All episodes of the selected task folders get the same --prompt, so press_the_red_button_2/_3/...
merge into one task. Output goes to $HF_LEROBOT_HOME/<repo-id> (default ~/.cache/huggingface/lerobot).
"""
import argparse
import bisect
import glob
import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ARM = [f'{s}_joint_{i}.pos' for s in ('left',) for i in range(1, 7)] + ['left_gripper.pos'] + \
      [f'right_joint_{i}.pos' for i in range(1, 7)] + ['right_gripper.pos']
CAM_KEYS = {'top': 'cam_high', 'left': 'cam_left_wrist', 'right': 'cam_right_wrist'}


def good_episode(ep: Path, min_seconds: float):
    cj, rj = ep / 'control' / 'control.jsonl', ep / 'control' / 'teleop_session.json'
    if not cj.exists() or not rj.exists() or not (ep / 'log' / 'cams.jsonl').exists():
        return None, 'missing files (not a direct-mode episode?)'
    outcome = str(json.load(open(rj)).get('outcome', ''))
    if not (outcome == 'completed' or 'operator stop' in outcome):
        return None, 'outcome: ' + outcome[:60]
    rows = [json.loads(x) for x in open(cj)]
    if len(rows) < 2 or rows[-1]['t'] - rows[0]['t'] < min_seconds:
        return None, 'too short'
    cams = {}
    for x in map(json.loads, open(ep / 'log' / 'cams.jsonl')):
        cams.setdefault(x['role'], []).append(x)
    if any(len(cams.get(r, [])) < 10 for r in CAM_KEYS):
        return None, 'a camera has <10 frames'
    for r in cams:
        cams[r].sort(key=lambda x: x['capture_monotonic'])
    return (rows, cams), 'ok'


def nearest(sorted_times, t):
    i = bisect.bisect_left(sorted_times, t)
    if i == 0:
        return 0
    if i == len(sorted_times):
        return len(sorted_times) - 1
    return i if sorted_times[i] - t < t - sorted_times[i - 1] else i - 1


def load_img(path: Path, size):
    return np.asarray(Image.open(path).convert('RGB').resize(size, Image.BILINEAR))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--episodes', type=Path, required=True, help='folder containing task folders')
    p.add_argument('--task-glob', default='press_the_red_button*')
    p.add_argument('--prompt', required=True)
    p.add_argument('--repo-id', default='local/yam_press_button')
    p.add_argument('--max-episodes', type=int, default=0, help='0 = all good episodes')
    p.add_argument('--min-seconds', type=float, default=5)
    p.add_argument('--fps', type=int, default=10)
    p.add_argument('--size', type=int, nargs=2, default=[320, 180], metavar=('W', 'H'))
    a = p.parse_args()

    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

    eps = sorted(Path(d) for d in glob.glob(str(a.episodes / a.task_glob / 'ep_*')) if os.path.isdir(d))
    chosen, report = [], []
    for ep in eps:
        data, why = good_episode(ep, a.min_seconds)
        report.append((ep.parent.name + '/' + ep.name, why))
        if data is not None:
            chosen.append((ep, data))
    if a.max_episodes:
        chosen = chosen[:a.max_episodes]
    for name, why in report:
        print(f'  {"USE " if why == "ok" else "skip"} {name}: {why}')
    if not chosen:
        raise SystemExit('No usable episodes found')

    out = HF_LEROBOT_HOME / a.repo_id
    if out.exists():
        shutil.rmtree(out)
    W, H = a.size
    img = {'dtype': 'image', 'shape': (H, W, 3), 'names': ['height', 'width', 'channel']}
    ds = LeRobotDataset.create(
        repo_id=a.repo_id, robot_type='yam_bimanual', fps=a.fps,
        features={
            **{f'observation.images.{k}': img for k in CAM_KEYS.values()},
            'observation.state': {'dtype': 'float32', 'shape': (14,), 'names': [ARM]},
            'action': {'dtype': 'float32', 'shape': (14,), 'names': [ARM]},
        },
        image_writer_threads=8, image_writer_processes=4)

    total = 0
    for ep, (rows, cams) in chosen:
        ct = [r['t'] for r in rows]
        cap = {r: [x['capture_monotonic'] for x in cams[r]] for r in cams}
        frames = 0
        for top in cams['top']:
            t = top['capture_monotonic']
            if t < ct[0] or t > ct[-1]:
                continue  # only while the arms were under teleop control
            row = rows[nearest(ct, t)]
            frame = {
                'observation.state': np.array([row['observation'][k] for k in ARM], np.float32),
                'action': np.array([row['action'][k] for k in ARM], np.float32),
                'task': a.prompt,
            }
            for role, key in CAM_KEYS.items():
                x = top if role == 'top' else cams[role][nearest(cap[role], t)]
                frame[f'observation.images.{key}'] = load_img(ep / 'log' / x['file'], (W, H))
            ds.add_frame(frame)
            frames += 1
        ds.save_episode()
        total += frames
        print(f'  wrote {ep.parent.name}/{ep.name}: {frames} frames')
    print(f'Dataset: {out}  episodes={len(chosen)} frames={total} fps={a.fps}')


if __name__ == '__main__':
    main()

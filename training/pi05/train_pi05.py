#!/usr/bin/env python3
"""pi0.5 fine-tuning configs for the bimanual YAM station, run through openpi's own scripts.

Registers two configs with openpi, then hands off to openpi's norm-stats or training script:
  pi05_yam_press_lora   LoRA fine-tune (~22.5 GB GPU memory per openpi), frozen base, no EMA
  pi05_yam_press_full   full fine-tune (> 70 GB per openpi; fits the 96 GB RTX PRO 6000)

Data: the LeRobot dataset from convert_to_lerobot.py (default repo id local/yam_press_button),
openpi's ALOHA transforms with adapt_to_pi=False (YAM joint space, not ALOHA's), delta joint actions
(grippers absolute), cameras cam_high / cam_left_wrist / cam_right_wrist, 10 fps, 1 s action chunks.
Starts from the public pi05_base checkpoint (downloaded automatically by openpi).

Usage (from ~/openpi):
  uv run python ~/robohack/training/pi05/train_pi05.py norm-stats pi05_yam_press_lora
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run python ~/robohack/training/pi05/train_pi05.py \
      train pi05_yam_press_lora --exp-name=first --overwrite [--num-train-steps=3000 ...]
Anything after the config name is passed to openpi's training CLI (tyro overrides).
"""
import dataclasses
import importlib
import os
import sys
from pathlib import Path

import openpi.models.pi0_config as pi0_config
import openpi.training.config as C
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as T

OPENPI = Path(os.environ.get('OPENPI_DIR', Path.home() / 'openpi'))
WORK = Path(os.environ.get('ROBOHACK_TRAIN_DIR', Path.home() / 'robohack-training'))
REPO_ID = os.environ.get('YAM_REPO_ID', 'local/yam_press_button')
PROMPT = os.environ.get('YAM_PROMPT', 'press the red button')
HORIZON = 10  # dataset is 10 fps -> 1 s action chunks

data = C.LeRobotAlohaDataConfig(
    repo_id=REPO_ID,
    adapt_to_pi=False,          # YAM joint space; don't apply ALOHA flips/gripper conversion
    use_delta_joint_actions=True,
    default_prompt=PROMPT,
    repack_transforms=T.Group(inputs=[T.RepackTransform({
        'images': {
            'cam_high': 'observation.images.cam_high',
            'cam_left_wrist': 'observation.images.cam_left_wrist',
            'cam_right_wrist': 'observation.images.cam_right_wrist',
        },
        'state': 'observation.state',
        'actions': 'action',
    })]),
)
common = dict(
    data=data,
    weight_loader=weight_loaders.CheckpointWeightLoader('gs://openpi-assets/checkpoints/pi05_base/params'),
    num_train_steps=3_000,
    batch_size=32,
    log_interval=50,
    save_interval=1_000,
    keep_period=1_000,
    wandb_enabled=False,
    assets_base_dir=str(WORK / 'assets'),
    checkpoint_base_dir=str(WORK / 'checkpoints'),
)
lora_model = pi0_config.Pi0Config(pi05=True, action_horizon=HORIZON,
                                  paligemma_variant='gemma_2b_lora', action_expert_variant='gemma_300m_lora')
CONFIGS = [
    C.TrainConfig(name='pi05_yam_press_lora', model=lora_model,
                  freeze_filter=lora_model.get_freeze_filter(), ema_decay=None, **common),
    C.TrainConfig(name='pi05_yam_press_full', model=pi0_config.Pi0Config(pi05=True, action_horizon=HORIZON),
                  **common),
]
for cfg in CONFIGS:
    C._CONFIGS_DICT[cfg.name] = cfg


# openpi's scripts must be importable by name: its data-loader workers are spawned processes that
# re-import the classes they receive (e.g. compute_norm_stats.RemoveStrings).
sys.path.insert(0, str(OPENPI / 'scripts'))


def load_script(name):
    return importlib.import_module(name)


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ('norm-stats', 'train'):
        sys.exit(__doc__)
    cmd, name = sys.argv[1], sys.argv[2]
    if cmd == 'norm-stats':
        load_script('compute_norm_stats').main(name)
    else:
        sys.argv = [sys.argv[0], name, *sys.argv[3:]]
        load_script('train').main(C.cli())


if __name__ == '__main__':
    main()

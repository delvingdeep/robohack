# pi0.5 fine-tuning on YAM teleop data

Fine-tunes [openpi](https://github.com/Physical-Intelligence/openpi)'s pi0.5 base model on episodes
recorded with `teleop/collect_episode*.sh`. Runs on a GPU machine (tested: 1x RTX PRO 6000 Blackwell,
96 GB, JAX 0.5.3).

## Setup (once)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/delvingdeep/robohack.git ~/robohack && (cd ~/robohack && git checkout pi05-training)
GIT_LFS_SKIP_SMUDGE=1 git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi.git ~/openpi
cd ~/openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync && GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

Copy the episodes to `~/robohack-data/episodes/` (for example with `rsync` from the laptop).

## 1. Convert episodes to a LeRobot dataset

```bash
cd ~/openpi && uv run python ~/robohack/training/pi05/convert_to_lerobot.py \
  --episodes ~/robohack-data/episodes --task-glob 'press_the_red_button*' \
  --prompt "press the red button" --repo-id local/yam_press_button --max-episodes 25
```

It skips failed, short and non-direct-mode episodes, and prints which ones it used. Output layout
(openpi ALOHA style): state/action = `[left j1..j6, left gripper, right j1..j6, right gripper]`,
cameras `cam_high` (top), `cam_left_wrist`, `cam_right_wrist`, 10 fps.

## 2. Normalization stats, then train

```bash
cd ~/openpi
uv run python ~/robohack/training/pi05/train_pi05.py norm-stats pi05_yam_press_lora
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run python ~/robohack/training/pi05/train_pi05.py \
  train pi05_yam_press_lora --exp-name=first --overwrite
```

| Config | What | GPU memory (openpi) |
|---|---|---|
| `pi05_yam_press_lora` | LoRA fine-tune, base frozen | > 22.5 GB |
| `pi05_yam_press_full` | Full fine-tune | > 70 GB |

Defaults: 3,000 steps, batch 32, 1 s action chunks (10 steps), delta joint actions with absolute
grippers, checkpoints every 1,000 steps in `~/robohack-training/checkpoints/<config>/<exp-name>/`.
Override with openpi flags, e.g. `--num-train-steps=5000 --batch-size=16`.

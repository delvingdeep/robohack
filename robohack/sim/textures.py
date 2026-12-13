"""Procedural textures for the station scene, generated once into assets/sim_textures/.

Deterministic (fixed seeds), so every build looks the same unless randomize.py
changes colours at run time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

TEX_DIR = Path(__file__).resolve().parent.parent / "assets" / "sim_textures"
VERSION = 1  # bump to regenerate after changing a generator


def _wood(size: int = 1024) -> Image.Image:
    """Oak-ish floor planks: warm brown, per-plank tone, wavy grain, dark seams."""
    rng = np.random.default_rng(7)
    h = w = size
    planks = 8
    pw = w // planks
    y = np.arange(h)[:, None]
    img = np.zeros((h, w, 3))
    base = np.array([118, 86, 56]) / 255
    for p in range(planks):
        x = np.arange(pw)[None, :]
        tone = rng.uniform(0.75, 1.15)
        phase = rng.uniform(0, 2 * np.pi)
        freq = rng.uniform(0.25, 0.45)
        grain = np.sin((x * freq + 6 * np.sin(y / rng.uniform(60, 140) + phase)) ) * 0.5 + 0.5
        grain = 0.82 + 0.18 * grain ** 3
        fine = rng.normal(0, 0.04, (h, pw))
        block = base * tone * (grain + fine)[..., None]
        # stagger plank ends
        cut = int(rng.uniform(0, h))
        block[max(cut - 2, 0):cut + 2] *= 0.45
        block[:, :2] *= 0.4  # seam
        img[:, p * pw:(p + 1) * pw] = block
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    return im.filter(ImageFilter.GaussianBlur(0.6))


def _whiteboard(size: int = 1024) -> Image.Image:
    """Glossy white laminate: near-uniform with faint low-frequency shading and marker ghosts."""
    rng = np.random.default_rng(3)
    low = rng.normal(0, 1, (16, 16))
    low = np.asarray(Image.fromarray(((low - low.min()) / np.ptp(low) * 255).astype(np.uint8)).resize(
        (size, size), Image.BICUBIC), float) / 255
    img = 0.965 + 0.035 * low + rng.normal(0, 0.006, (size, size))
    rgb = np.stack([img, img, img * 1.0], -1)
    im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    return im.filter(ImageFilter.GaussianBlur(1.0))


def _wall(size: int = 512) -> Image.Image:
    """Painted wall with slight mottling."""
    rng = np.random.default_rng(11)
    n = rng.normal(0, 1, (32, 32))
    n = np.asarray(Image.fromarray(((n - n.min()) / np.ptp(n) * 255).astype(np.uint8)).resize(
        (size, size), Image.BICUBIC), float) / 255
    v = 0.93 + 0.07 * n
    return Image.fromarray((np.stack([v, v * 0.98, v * 0.95], -1) * 255).astype(np.uint8))


GENERATORS = {"wood.png": _wood, "whiteboard.png": _whiteboard, "wall.png": _wall}


def ensure() -> Path:
    """Generate any missing texture; return the texture directory."""
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    stamp = TEX_DIR / f".v{VERSION}"
    for name, gen in GENERATORS.items():
        path = TEX_DIR / name
        if not path.exists() or not stamp.exists():
            gen().save(path)
    stamp.touch()
    return TEX_DIR

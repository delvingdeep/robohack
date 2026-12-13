"""Make sim renders look like frames from the station's camera relay.

Measured on the real overhead frame (assets/station/reference/top_20261213.jpg):
* 640x360, MJPEG at JPEG quality 80 with 4:2:0 chroma subsampling;
* sensor noise ~1.9/255 std on the flat table after compression;
* a black 251x29 px box at the top left with a white "HH:MM:SS.s #frame" stamp.

`relay_look()` applies the same pipeline (noise, slight lens blur, the stamp, JPEG
round trip) so a policy sees the same artefacts in sim and on the robot. Masking the
stamp box in both (`STAMP_BOX`) is the safer choice for learned policies.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

WIDTH, HEIGHT = 640, 360
JPEG_QUALITY = 80
STAMP_BOX = (0, 0, 251, 29)  # x0, y0, x1, y1 (exclusive)

_font: ImageFont.ImageFont | None = None


def _stamp_font() -> ImageFont.ImageFont:
    global _font
    if _font is None:
        for name in ("DejaVuSansMono-Bold.ttf", "Menlo.ttc", "Courier New Bold.ttf"):
            try:
                _font = ImageFont.truetype(name, 19)
                break
            except OSError:
                continue
        else:
            _font = ImageFont.load_default(size=19)
    return _font


def draw_stamp(img: Image.Image, t: float, frame: int) -> None:
    """The relay's timestamp box: wall-clock time to 0.1 s and the frame counter."""
    hh, rem = divmod(t % 86400, 3600)
    mm, ss = divmod(rem, 60)
    d = ImageDraw.Draw(img)
    d.rectangle((STAMP_BOX[0], STAMP_BOX[1], STAMP_BOX[2] - 1, STAMP_BOX[3] - 1), fill=(0, 0, 0))
    d.text((9, 5), f"{int(hh):02d}:{int(mm):02d}:{ss:04.1f} #{frame}", font=_stamp_font(), fill=(255, 255, 255))


def relay_look(rgb: np.ndarray, rng: np.random.Generator | None = None, *, noise: float = 2.6,
               blur: float = 0.5, stamp: bool = True, t: float = 13 * 3600, frame: int = 0,
               jpeg_quality: int = JPEG_QUALITY, gain: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> np.ndarray:
    """Noise, lens blur, timestamp box and an MJPEG round trip, like a frame from the relay.

    gain: per-channel multiplier before noise (white balance / exposure drift).
    """
    rng = rng or np.random.default_rng()
    img = Image.fromarray(rgb)
    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(img).astype(np.float32) * np.asarray(gain, np.float32)
    if noise > 0:
        a += rng.normal(0, noise, a.shape)
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if stamp:
        draw_stamp(img, t, frame)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=jpeg_quality, subsampling=2)  # 2 = 4:2:0, as the relay
    return np.asarray(Image.open(buf).convert("RGB"))


def mask_stamp(rgb: np.ndarray, value: int = 0) -> np.ndarray:
    """Black out the stamp box (apply to real and sim frames alike before a policy sees them)."""
    out = rgb.copy()
    x0, y0, x1, y1 = STAMP_BOX
    out[y0:y1, x0:x1] = value
    return out

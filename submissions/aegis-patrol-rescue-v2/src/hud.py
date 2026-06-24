"""HUD overlay — draw state, sensor readings onto a frame using Pillow.

v2: HUD color is also driven by the FSM state, mirroring the laser color.
The HUD shows a left-side status panel and a bottom progress bar.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .fsm import STATE_COLORS


def _font(size: int = 18) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except Exception:
        return ImageFont.load_default()


def _state_to_rgb255(state: str) -> tuple[int, int, int]:
    """Convert the fsm STATE_COLORS (rgba in [0,1]) to an 8-bit RGB tuple."""
    r, g, b, _a = STATE_COLORS.get(state, (1, 1, 1, 1))
    return (int(r * 255), int(g * 255), int(b * 255))


def overlay(
    frame: np.ndarray,
    state: str,
    ball_distance: float,
    ball_bearing: float,
    t: float,
    fps: float,
    progress: float = 0.0,
) -> np.ndarray:
    """Return a new frame with HUD text drawn in the top-left corner.

    progress: 0..1 representing how far along the 6-state sequence we are.
    """
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    font = _font(16)
    big = _font(22)

    state_rgb = _state_to_rgb255(state)

    # Top-left status panel
    draw.rectangle([(6, 6), (320, 130)], fill=(0, 0, 0, 180))
    draw.text((14, 10), f"State: {state}", fill=state_rgb, font=big)
    draw.text((14, 42), f"Ball:  {ball_distance:.2f} m", fill=(255, 255, 255), font=font)
    draw.text((14, 60), f"Brng:  {math.degrees(ball_bearing):.1f} deg", fill=(200, 200, 255), font=font)
    draw.text((14, 78), f"t:     {t:5.1f} s  ({fps:.0f} fps)", fill=(180, 255, 180), font=font)
    draw.text((14, 100), f"Stage: {int(progress * 6)}/6", fill=state_rgb, font=font)

    # Bottom progress bar
    bar_y = frame.shape[0] - 24
    bar_w = frame.shape[1] - 24
    draw.rectangle([(12, bar_y), (12 + bar_w, bar_y + 10)], fill=(40, 40, 40))
    fill_w = int(bar_w * max(0.0, min(1.0, progress)))
    if fill_w > 0:
        draw.rectangle([(12, bar_y), (12 + fill_w, bar_y + 10)], fill=state_rgb)

    return np.array(img)

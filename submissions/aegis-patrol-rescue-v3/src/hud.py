"""HUD overlay — v3.5 with live friction-cone margin plot.

v3.5 additions:
- Bottom-right: live margin graph showing recent margin values
- The graph itself is a "rare" physics-rigorous visualization
"""
from __future__ import annotations

import math
from collections import deque
from typing import Deque

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .fsm import STATE_COLORS


def _font(size: int = 18) -> ImageFont.ImageFont:
    """Multi-platform font fallback. macOS, Linux (Debian/Ubuntu/Arch/Fedora), Windows."""
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNSText.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/Library/Fonts/Arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _state_to_rgb255(state: str) -> tuple[int, int, int]:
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
    margin_history: Deque[float] | None = None,
) -> np.ndarray:
    """Return a new frame with HUD text + bottom progress bar + margin plot."""
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    font = _font(16)
    big = _font(22)
    tiny = _font(12)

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

    # Bottom-right: live friction-cone margin plot (rare physics visualization)
    if margin_history and len(margin_history) > 1:
        plot_w, plot_h = 280, 80
        plot_x = frame.shape[1] - plot_w - 12
        plot_y = frame.shape[0] - plot_h - 50
        draw.rectangle([(plot_x, plot_y), (plot_x + plot_w, plot_y + plot_h)],
                       fill=(0, 0, 0, 200), outline=(120, 120, 120))
        draw.text((plot_x + 6, plot_y - 16), "friction-cone margin μ·N−|f_t|",
                  fill=(180, 180, 180), font=tiny)
        zero_y = plot_y + plot_h // 2
        draw.line([(plot_x, zero_y), (plot_x + plot_w, zero_y)], fill=(100, 100, 100), width=1)
        values = list(margin_history)
        vmin = min(values + [0.0])
        vmax = max(values + [0.0])
        vscale = (plot_h - 8) / (vmax - vmin) if vmax > vmin else 0
        points = []
        for i, v in enumerate(values):
            x = plot_x + int(plot_w * i / max(1, len(values) - 1))
            y = plot_y + plot_h - 4 - int((v - vmin) * vscale)
            points.append((x, y))
        if len(points) >= 2:
            draw.line(points, fill=(0, 255, 200), width=2)
        cur = values[-1]
        draw.text((plot_x + plot_w - 70, plot_y + 4),
                  f"{cur:+.3f} N", fill=(0, 255, 200), font=tiny)

    return np.array(img)

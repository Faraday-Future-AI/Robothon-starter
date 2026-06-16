"""Offscreen rendering + telemetry HUD overlay.

Keeps the visualization concern out of the controller. The HUD is intentionally
light and minimal: translucent panels, one focal readout (the yaw dial), and a
contact-force strip — so the physics, not the chrome, stays the focal point.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .hand import FINGERS

# Light, calm palette: neutrals + two accents (blue = live, amber = target).
INK = (31, 41, 51)
MUTED = (120, 132, 145)
PANEL = (255, 255, 255, 205)
LIVE = (47, 107, 216)
TARGET = (240, 169, 10)
OK = (46, 158, 91)
TRACK = (210, 215, 222)


@dataclass
class Camera:
    azimuth: float = 122.0
    elevation: float = -48.0
    distance: float = 0.33
    lookat: tuple[float, float, float] = (0.045, 0.02, 0.15)

    def to_mjv(self) -> mujoco.MjvCamera:
        cam = mujoco.MjvCamera()
        cam.azimuth = self.azimuth
        cam.elevation = self.elevation
        cam.distance = self.distance
        cam.lookat[:] = self.lookat
        return cam


def _font(size: int) -> ImageFont.FreeTypeFont:
    # Scalable built-in font -> portable across machines (no system-font deps).
    return ImageFont.load_default(size=size)


@dataclass
class HudInfo:
    phase: str
    t: float
    target_yaw: float
    yaw: float
    yaw_err: float
    obj_z: float
    contacts: dict[str, float]
    n_contact: int
    success: bool
    perturbing: bool = False
    perturb_force: float = 0.0


def _panel(draw: ImageDraw.ImageDraw, box, radius=14) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=PANEL,
                           outline=(225, 228, 233, 255), width=1)


def draw_hud(frame: np.ndarray, info: HudInfo) -> np.ndarray:
    h, w = frame.shape[:2]
    base = Image.fromarray(frame).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    f_title = _font(26)
    f_lbl = _font(16)
    f_big = _font(40)
    f_sm = _font(14)

    # --- title bar ---
    _panel(d, (20, 18, 620, 70))
    d.text((36, 28), "DexLab", font=f_title, fill=INK)
    d.text((150, 36), "LEAP Hand · In-Hand Reorientation", font=f_lbl, fill=MUTED)
    # phase chip
    chip = info.phase.upper()
    cw = d.textlength(chip, font=f_sm) + 24
    d.rounded_rectangle((620 - cw - 14, 30, 620 - 14, 58), radius=12, fill=LIVE)
    d.text((620 - cw - 14 + 12, 36), chip, font=f_sm, fill=(255, 255, 255))

    # --- yaw dial (focal readout), top-right ---
    cx, cy, R = w - 110, 110, 64
    _panel(d, (w - 250, 20, w - 20, 230))
    d.text((w - 234, 30), "OBJECT YAW", font=f_sm, fill=MUTED)
    # dial track
    d.arc((cx - R, cy - R, cx + R, cy + R), 0, 360, fill=TRACK, width=10)

    def ang(deg):  # screen angle: 0deg up, clockwise
        return np.deg2rad(deg - 90.0)

    # target tick
    ta = ang(info.target_yaw)
    d.line((cx, cy, cx + (R + 8) * np.cos(ta), cy + (R + 8) * np.sin(ta)),
           fill=TARGET, width=4)
    # progress arc from 0 to current yaw
    start = -90.0
    sweep = float(np.clip(info.yaw, -360, 360))
    d.arc((cx - R, cy - R, cx + R, cy + R), start, start + sweep,
          fill=LIVE, width=10)
    # current needle
    ca = ang(info.yaw)
    d.line((cx, cy, cx + R * np.cos(ca), cy + R * np.sin(ca)), fill=INK, width=3)
    d.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill=INK)
    yaw_txt = f"{info.yaw:5.1f}°"
    d.text((cx - d.textlength(yaw_txt, font=f_big) / 2, cy + R + 14), yaw_txt,
           font=f_big, fill=INK)

    # target / error line
    d.text((w - 234, 196), f"target {info.target_yaw:.0f}°   err {info.yaw_err:+.1f}°",
           font=f_sm, fill=MUTED)

    # --- contact strip, bottom-left ---
    bx, by = 24, h - 150
    _panel(d, (bx - 4, by - 30, bx + 300, by + 118))
    d.text((bx + 8, by - 22), "FINGERTIP CONTACT FORCE", font=f_sm, fill=MUTED)
    order = ["index", "middle", "ring", "thumb"]
    fmax = 24.0
    for i, fng in enumerate(order):
        y = by + 6 + i * 28
        force = info.contacts.get(fng, 0.0)
        d.text((bx + 8, y), fng[:3].upper(), font=f_sm, fill=INK)
        x0 = bx + 56
        d.rounded_rectangle((x0, y + 1, x0 + 180, y + 15), radius=6, fill=TRACK)
        frac = float(np.clip(force / fmax, 0, 1))
        col = OK if force >= 0.6 else MUTED
        if frac > 0.02:
            d.rounded_rectangle((x0, y + 1, x0 + 6 + frac * 174, y + 15),
                                radius=6, fill=col)
        d.text((x0 + 188, y), f"{force:4.1f}N", font=f_sm, fill=MUTED)

    # --- status line, bottom-right ---
    sx = w - 300
    _panel(d, (sx - 4, h - 78, w - 20, h - 20))
    grip_col = OK if info.n_contact >= 2 else TARGET
    d.text((sx + 8, h - 70), f"grip points: {info.n_contact}/4", font=f_lbl, fill=grip_col)
    d.text((sx + 8, h - 46),
           f"object height: {info.obj_z * 100:5.1f} cm   t={info.t:4.1f}s",
           font=f_sm, fill=MUTED)
    if info.success:
        d.rounded_rectangle((sx + 150, h - 72, w - 28, h - 30), radius=10, fill=OK)
        d.text((sx + 168, h - 64), "TARGET REACHED", font=f_sm, fill=(255, 255, 255))

    # Perturbation banner: the shove barely moves the firmly-gripped object, so
    # annotate it explicitly to make the stability test legible.
    if info.perturbing:
        bw = 360
        d.rounded_rectangle(((w - bw) // 2, 86, (w + bw) // 2, 124), radius=12,
                            fill=(216, 74, 60, 230))
        msg = f"PERTURBATION  {info.perturb_force:.1f} N lateral  →  grip holds"
        d.text(((w - d.textlength(msg, font=f_lbl)) // 2, 95), msg, font=f_lbl,
               fill=(255, 255, 255))

    out = Image.alpha_composite(base, overlay).convert("RGB")
    return np.asarray(out)

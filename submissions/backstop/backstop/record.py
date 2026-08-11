"""Demo recording: film a real run, with an HUD that shows only measured values.

The video comes from the same code path as the results table — no separate demo
mode, no scripted playback. The HUD draws the monitor's actual inputs (fingertip
touch, wrist force, commanded torque saturation) and its actual verdict, so a
viewer can see the evidence at the moment the alarm fires rather than take the
alarm on faith.

Glyphs come from a small built-in 5x7 bitmap font, so the overlay needs no font
files and nothing beyond numpy.
"""

from __future__ import annotations

import numpy as np

# 5x7 bitmap font, uppercase + digits + a little punctuation. Each glyph is five
# columns of seven bits, MSB at the top.
_FONT = {
    "A": (0x1F, 0x24, 0x44, 0x24, 0x1F), "B": (0x7F, 0x49, 0x49, 0x49, 0x36),
    "C": (0x3E, 0x41, 0x41, 0x41, 0x22), "D": (0x7F, 0x41, 0x41, 0x22, 0x1C),
    "E": (0x7F, 0x49, 0x49, 0x49, 0x41), "F": (0x7F, 0x48, 0x48, 0x48, 0x40),
    "G": (0x3E, 0x41, 0x49, 0x49, 0x2F), "H": (0x7F, 0x08, 0x08, 0x08, 0x7F),
    "I": (0x00, 0x41, 0x7F, 0x41, 0x00), "J": (0x02, 0x01, 0x41, 0x7E, 0x40),
    "K": (0x7F, 0x08, 0x14, 0x22, 0x41), "L": (0x7F, 0x01, 0x01, 0x01, 0x01),
    "M": (0x7F, 0x20, 0x18, 0x20, 0x7F), "N": (0x7F, 0x10, 0x08, 0x04, 0x7F),
    "O": (0x3E, 0x41, 0x41, 0x41, 0x3E), "P": (0x7F, 0x48, 0x48, 0x48, 0x30),
    "Q": (0x3E, 0x41, 0x45, 0x42, 0x3D), "R": (0x7F, 0x48, 0x4C, 0x4A, 0x31),
    "S": (0x32, 0x49, 0x49, 0x49, 0x26), "T": (0x40, 0x40, 0x7F, 0x40, 0x40),
    "U": (0x7E, 0x01, 0x01, 0x01, 0x7E), "V": (0x7C, 0x02, 0x01, 0x02, 0x7C),
    "W": (0x7E, 0x01, 0x0E, 0x01, 0x7E), "X": (0x63, 0x14, 0x08, 0x14, 0x63),
    "Y": (0x60, 0x10, 0x0F, 0x10, 0x60), "Z": (0x43, 0x45, 0x49, 0x51, 0x61),
    "0": (0x3E, 0x45, 0x49, 0x51, 0x3E), "1": (0x00, 0x21, 0x7F, 0x01, 0x00),
    "2": (0x21, 0x43, 0x45, 0x49, 0x31), "3": (0x22, 0x41, 0x49, 0x49, 0x36),
    "4": (0x0C, 0x14, 0x24, 0x7F, 0x04), "5": (0x72, 0x51, 0x51, 0x51, 0x4E),
    "6": (0x1E, 0x29, 0x49, 0x49, 0x06), "7": (0x40, 0x47, 0x48, 0x50, 0x60),
    "8": (0x36, 0x49, 0x49, 0x49, 0x36), "9": (0x30, 0x49, 0x49, 0x4A, 0x3C),
    " ": (0, 0, 0, 0, 0), ".": (0, 0, 1, 0, 0), ",": (0, 1, 2, 0, 0),
    ":": (0, 0x14, 0, 0, 0), "-": (0x08, 0x08, 0x08, 0x08, 0x08),
    "/": (0x01, 0x02, 0x0C, 0x10, 0x60), "?": (0x20, 0x40, 0x45, 0x48, 0x30),
    "!": (0, 0, 0x5F, 0, 0), "%": (0x63, 0x64, 0x08, 0x13, 0x63),
    "(": (0, 0x1C, 0x22, 0x41, 0), ")": (0, 0x41, 0x22, 0x1C, 0),
    "+": (0x08, 0x08, 0x3E, 0x08, 0x08), "=": (0x14, 0x14, 0x14, 0x14, 0x14),
    "<": (0x08, 0x14, 0x22, 0x41, 0), ">": (0, 0x41, 0x22, 0x14, 0x08),
    "N/A": (0, 0, 0, 0, 0),
}


def draw_text(rgb: np.ndarray, x: int, y: int, text: str, colour=(235, 240, 245), scale: int = 2):
    """Blit a string into an RGB array. Silently clips at the edges."""
    colour = np.array(colour, dtype=np.uint8)
    cx = x
    for char in text.upper():
        glyph = _FONT.get(char)
        if glyph is None:
            cx += 6 * scale
            continue
        for col, bits in enumerate(glyph):
            for row in range(7):
                if bits & (1 << (6 - row)):
                    px, py = cx + col * scale, y + row * scale
                    if 0 <= py < rgb.shape[0] - scale and 0 <= px < rgb.shape[1] - scale:
                        rgb[py : py + scale, px : px + scale] = colour
        cx += 6 * scale
    return cx


def draw_bar(rgb, x, y, w, h, frac, colour, back=(38, 46, 52)):
    """Horizontal meter, clamped to [0, 1]."""
    frac = float(np.clip(frac, 0.0, 1.0))
    rgb[y : y + h, x : x + w] = np.array(back, dtype=np.uint8)
    filled = int(w * frac)
    if filled > 0:
        rgb[y : y + h, x : x + filled] = np.array(colour, dtype=np.uint8)


def panel(rgb, x, y, w, h, alpha=0.55):
    """Darken a region so text stays readable over the scene."""
    region = rgb[y : y + h, x : x + w].astype(np.float32)
    rgb[y : y + h, x : x + w] = (region * (1.0 - alpha)).astype(np.uint8)




class Recorder:
    """Collects annotated frames and writes an mp4."""

    def __init__(self, episode, renderer, fps: int = 30):
        self.ep = episode
        self.renderer = renderer
        self.fps = fps
        self.frames: list[np.ndarray] = []
        self.every = max(1, int(round(1.0 / (fps * episode.arm.dt))))
        self._count = 0
        self.caption = ""
        self.banner = ""
        self._banner_until = -1.0

    def maybe_capture(self, camera: str = "cinematic") -> None:
        self._count += 1
        if self._count % self.every:
            return
        self.capture(camera)

    def capture(self, camera: str = "cinematic") -> None:
        frame = self.renderer.frame(camera).copy()
        self._overlay(frame)
        self.frames.append(frame)

    def flash(self, text: str, seconds: float = 2.5) -> None:
        self.banner = text
        self._banner_until = float(self.ep.cell.data.time) + seconds

    def _overlay(self, rgb: np.ndarray) -> None:
        ep, c = self.ep, self.ep.cell
        arm, mt = ep.arm, ep.metrics
        h, w = rgb.shape[:2]
        cfg = ep.config

        panel(rgb, 0, 0, w, 74)
        draw_text(rgb, 16, 12, "BACKSTOP  FAULT DETECTION AND RECOVERY", (240, 244, 248), 2)
        draw_text(rgb, 16, 44,
                  f"MODE {getattr(ep, 'mode_label', '?').upper()}   "
                  f"INJECTED FAULT {cfg.fault.upper()}   T {c.data.time:5.1f}S",
                  (150, 200, 220), 1)

        # ---- what the monitor is actually looking at ----
        panel(rgb, 16, h - 150, 430, 134)
        draw_text(rgb, 28, h - 142, "MONITOR INPUTS", (200, 214, 224), 1)
        touch = c.touch
        draw_text(rgb, 28, h - 122, "FINGERTIP TOUCH", (150, 200, 220), 1)
        draw_bar(rgb, 190, h - 122, 240, 12, float(np.max(touch)) / 30.0,
                 (110, 205, 150) if float(np.max(touch)) > 0.6 else (232, 96, 84))
        draw_text(rgb, 28, h - 102, f"{touch[0]:5.1f} / {touch[1]:5.1f} N", (210, 224, 234), 1)

        force = arm.contact_magnitude
        draw_text(rgb, 28, h - 80, "WRIST FORCE", (150, 200, 220), 1)
        draw_bar(rgb, 190, h - 80, 240, 12, force / 120.0,
                 (232, 96, 84) if force > 60 else (110, 205, 150))
        draw_text(rgb, 28, h - 60, f"{force:5.1f} N   DAMAGE AT 120", (210, 224, 234), 1)

        sat = int(np.sum(arm.saturated))
        draw_text(rgb, 28, h - 38, f"TORQUE SATURATED JOINTS: {sat}",
                  (250, 210, 90) if sat else (150, 200, 220), 1)

        # ---- mission ----
        panel(rgb, w - 300, h - 150, 284, 134)
        draw_text(rgb, w - 288, h - 142, "MISSION", (200, 214, 224), 1)
        draw_text(rgb, w - 288, h - 120, f"SEATED {mt.seated} OF 3",
                  (110, 205, 150) if mt.seated == 3 else (200, 214, 224), 1)
        draw_text(rgb, w - 288, h - 100, f"ALARMS {len(getattr(ep.monitor, 'alarms', []) or [])}",
                  (250, 210, 90), 1)
        draw_text(rgb, w - 288, h - 80, f"RECOVERIES {mt.recoveries}", (200, 214, 224), 1)
        draw_text(rgb, w - 288, h - 60, f"PEAK {mt.peak_contact:5.0f} N", (200, 214, 224), 1)
        if mt.safe_stop:
            draw_text(rgb, w - 288, h - 38, "SAFE STOP", (250, 210, 90), 1)

        if self.caption:
            panel(rgb, 0, h - 190, w, 32)
            draw_text(rgb, 16, h - 183, self.caption[:80], (235, 240, 245), 1)
        if self.banner and c.data.time < self._banner_until:
            panel(rgb, w // 2 - 300, 92, 600, 40, alpha=0.75)
            draw_text(rgb, w // 2 - 288, 102, self.banner[:60], (250, 210, 90), 2)

    def write(self, path: str) -> str:
        import imageio.v2 as imageio

        if not self.frames:
            raise RuntimeError("no frames captured")
        writer = imageio.get_writer(path, fps=self.fps, quality=8, macro_block_size=None)
        for frame in self.frames:
            writer.append_data(frame)
        writer.close()
        return path

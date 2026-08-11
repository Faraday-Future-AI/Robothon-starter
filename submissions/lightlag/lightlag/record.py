"""Demo recording: run an episode for real and film it, with an honest HUD.

The video is produced by running the same code the results table comes from —
no separate demo path, no scripted playback. Whatever the controller does on the
day is what ends up on screen, including the failures.

The HUD draws only quantities the system actually has: measured contact force,
the commanded ceiling, station-keeping error, link latency, and the state of the
human/vehicle exchange. Nothing on the overlay is narration.

Glyphs are drawn from a tiny built-in 5x7 bitmap font so that the overlay needs
no font files and no image library beyond numpy.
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
        self.event = ""

    def maybe_capture(self, camera: str = "cinematic") -> None:
        self._count += 1
        if self._count % self.every:
            return
        self.capture(camera)

    def capture(self, camera: str = "cinematic") -> None:
        frame = self.renderer.frame(camera).copy()
        self._overlay(frame)
        self.frames.append(frame)

    def _overlay(self, rgb: np.ndarray) -> None:
        ep, s = self.ep, self.ep.scene
        h, w = rgb.shape[:2]
        arm, station = ep.arm, ep.station
        cfg = ep.config

        # ---- title strip ----
        panel(rgb, 0, 0, w, 74)
        draw_text(rgb, 16, 12, "LIGHTLAG  SUBSEA PANEL INTERVENTION", (240, 244, 248), 2)
        draw_text(
            rgb, 16, 42,
            f"ROUND TRIP {2 * cfg.latency:.1f}S   CURRENT {cfg.current_speed:.2f} M/S   "
            f"VIS {cfg.visibility:.2f}   T {s.data.time:5.1f}S",
            (150, 200, 220), 1,
        )

        # ---- force meter: measured contact against the commanded ceiling ----
        force = arm.contact_magnitude
        cap = arm.gains.max_force
        damage = s.limits.damage_force
        panel(rgb, 16, h - 132, 420, 116)
        draw_text(rgb, 28, h - 122, "CONTACT FORCE", (200, 214, 224), 1)
        hot = force > 0.75 * damage
        draw_bar(rgb, 28, h - 104, 392, 16, force / damage,
                 (232, 96, 84) if hot else (110, 205, 150))
        # ceiling ticks
        for value, colour in ((cap, (250, 210, 90)), (damage, (232, 96, 84))):
            tick = 28 + int(392 * value / damage)
            rgb[h - 110 : h - 82, min(tick, 28 + 391)] = np.array(colour, dtype=np.uint8)
        draw_text(rgb, 28, h - 78,
                  f"{force:5.1f} N   LIMIT {cap:.0f}   DAMAGE {damage:.0f}", (210, 224, 234), 1)
        draw_text(rgb, 28, h - 58,
                  f"STATION ERR {station.position_error * 1000:4.0f} MM   "
                  f"THRUST SAT {station.last_saturated}", (150, 200, 220), 1)
        state = "YIELDING" if arm.last_yielding else ("AT LIMIT" if arm.last_clamped else "FREE")
        draw_text(rgb, 28, h - 38, f"LOCAL LOOP: {state}", (250, 210, 90) if state != "FREE" else (150, 200, 220), 1)

        # ---- mission state ----
        mt = ep.metrics
        panel(rgb, w - 330, h - 132, 314, 116)
        stages = [("UNLOCK", mt.unlocked), ("EXTRACT", mt.extracted), ("SEAT", mt.seated)]
        for i, (label, done) in enumerate(stages):
            colour = (110, 205, 150) if done else (120, 132, 142)
            draw_text(rgb, w - 318, h - 122 + i * 22, f"{'X' if done else '-'} {label}", colour, 1)
        draw_text(rgb, w - 318, h - 52, f"HUMAN ACTIONS {mt.interventions}", (200, 214, 224), 1)
        draw_text(rgb, w - 318, h - 32, f"QUERIES {mt.queries}", (200, 214, 224), 1)

        # ---- caption / event banner ----
        if self.caption:
            panel(rgb, 0, h - 176, w, 34)
            draw_text(rgb, 16, h - 168, self.caption[:78], (235, 240, 245), 1)
        if self.event:
            panel(rgb, w // 2 - 260, 96, 520, 40, alpha=0.72)
            draw_text(rgb, w // 2 - 246, 106, self.event[:62], (250, 210, 90), 2)

    def write(self, path: str) -> str:
        import imageio.v2 as imageio

        if not self.frames:
            raise RuntimeError("no frames captured")
        writer = imageio.get_writer(path, fps=self.fps, quality=8, macro_block_size=None)
        for frame in self.frames:
            writer.append_data(frame)
        writer.close()
        return path

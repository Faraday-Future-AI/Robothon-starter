"""Offscreen video recording with an optional text HUD.

`VideoRecorder` is a simulation hook, exactly like `EpisodeLogger`: register it on
the cell and every N-th physics step is rendered with `mujoco.Renderer` and
streamed straight into an mp4 file, so memory use stays flat for long episodes.

The HUD (simulation clock, current phase, live mass estimate, tactile readings)
is drawn with Pillow when it is installed.  If Pillow is missing the video is
still produced, just without the overlay.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Sequence

import mujoco
import numpy as np

try:  # optional, only needed for the text overlay
    from PIL import Image, ImageDraw, ImageFont

    _PIL = True
except Exception:  # pragma: no cover - Pillow is optional
    _PIL = False


def _load_font(size: int):
    if not _PIL:
        return None
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/arialbd.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


class VideoRecorder:
    """Renders the running simulation to an mp4 file."""

    def __init__(
        self,
        path: str | Path,
        cell,
        *,
        camera: str = "overview",
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        speed: float = 1.0,
        hud: bool = True,
        title: str = "SortSense - tactile mass-sorting cell",
        info_fn: Optional[Callable[[], Sequence[str]]] = None,
        show_contacts: bool = False,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cell = cell
        self.camera = camera
        self.fps = int(fps)
        self.title = title
        self.info_fn = info_fn
        self.hud = bool(hud) and _PIL

        self.stride = max(1, int(round(1.0 / (self.fps * float(speed) * cell.dt))))
        self._renderer = mujoco.Renderer(cell.model, height=height, width=width)
        self._scene_option = mujoco.MjvOption()
        if show_contacts:
            self._scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            self._scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True

        self._title_font = _load_font(26)
        self._body_font = _load_font(20)
        self._writer = None
        self._steps = 0
        self.frames = 0

    # ------------------------------------------------------------------ writing
    def _ensure_writer(self):
        if self._writer is None:
            import imageio.v2 as imageio

            self._writer = imageio.get_writer(
                str(self.path), fps=self.fps, macro_block_size=None, quality=8)
        return self._writer

    def _overlay(self, frame: np.ndarray) -> np.ndarray:
        if not self.hud:
            return frame
        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image, "RGBA")
        lines = list(self.info_fn()) if self.info_fn is not None else []
        box_h = 54 + 26 * len(lines)
        draw.rectangle([(24, 20), (24 + 560, 20 + box_h)], fill=(8, 10, 14, 165))
        draw.text((44, 34), self.title, font=self._title_font, fill=(255, 236, 214, 255))
        for i, line in enumerate(lines):
            draw.text((44, 70 + 26 * i), line, font=self._body_font,
                      fill=(226, 232, 240, 255))
        return np.asarray(image)

    # --------------------------------------------------------------------- hook
    def __call__(self, cell) -> None:
        self._steps += 1
        if self._steps % self.stride:
            return
        self.capture()

    def capture(self) -> None:
        self._renderer.update_scene(self.cell.data, camera=self.camera,
                                    scene_option=self._scene_option)
        frame = self._renderer.render()
        self._ensure_writer().append_data(self._overlay(np.asarray(frame)))
        self.frames += 1

    def hold_frames(self, count: int) -> None:
        """Repeat the current view, e.g. to let the opening shot breathe."""
        for _ in range(int(count)):
            self.capture()

    # ------------------------------------------------------------------- finish
    def close(self) -> dict:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        self._renderer.close()
        return {"path": str(self.path), "frames": self.frames,
                "fps": self.fps, "duration_s": round(self.frames / max(1, self.fps), 2)}

    def __enter__(self) -> "VideoRecorder":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

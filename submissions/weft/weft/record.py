"""Offscreen rendering to MP4.

The demo video has to be produced by running the submitted code, so recording is
part of the library rather than a separate editing step: a task run and the
video of that run are the same execution, and the numbers burned into the
summary are the numbers that run measured.

Note the offscreen framebuffer is declared in the model (<global offwidth/
offheight>) and defaults to 640x480 — requesting a larger render than that
raises rather than silently downscaling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from .cell import Cell


@dataclass
class Recorder:
    """Captures frames from a Cell at a fixed output frame rate.

    Attach with `cell.on_step.append(recorder)`; it decimates the physics rate
    down to `fps` itself, so tasks stay unaware they are being filmed.
    """

    cell: Cell
    width: int = 1280
    height: int = 720
    fps: int = 30
    camera: str = "demo"
    frames: list[np.ndarray] = field(default_factory=list)
    _renderer: mujoco.Renderer | None = None
    _every: int = 0
    _i: int = 0

    def __post_init__(self) -> None:
        self._renderer = mujoco.Renderer(
            self.cell.model, height=self.height, width=self.width
        )
        self._every = max(1, int(round(1.0 / (self.fps * self.cell.dt))))

    def __call__(self, cell: Cell) -> None:
        if self._i % self._every == 0:
            self.capture()
        self._i += 1

    def capture(self, camera: str | None = None) -> np.ndarray:
        assert self._renderer is not None
        self._renderer.update_scene(self.cell.data, camera=camera or self.camera)
        px = self._renderer.render()
        self.frames.append(px.copy())
        return px

    def hold(self, seconds: float) -> None:
        """Repeat the last frame — used to let a result sit on screen."""
        if not self.frames:
            return
        for _ in range(int(seconds * self.fps)):
            self.frames.append(self.frames[-1])

    def save(self, path: str | Path, quality: int = 8) -> Path:
        import imageio.v2 as imageio

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not self.frames:
            raise ValueError("no frames captured")
        imageio.mimwrite(
            path, self.frames, fps=self.fps, quality=quality, macro_block_size=1
        )
        return path

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

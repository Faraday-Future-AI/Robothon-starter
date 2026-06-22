"""Offscreen frame capture -> mp4, plus on-frame HUD overlay.

A FrameRecorder is passed as the `recorder` callback into the scan controller;
it renders the scene every `stride` sim steps and accumulates frames. The HUD
shows the input text, the characters decoded so far, and a live tactile readout.
"""

from __future__ import annotations

import os

import numpy as np
import mujoco

try:
    from PIL import Image, ImageDraw
    _HAVE_PIL = True
except Exception:  # pragma: no cover
    _HAVE_PIL = False


class FrameRecorder:
    def __init__(self, model, data, width=1280, height=720, stride=8,
                 cam_distance=0.42, cam_azimuth=90, cam_elevation=-32,
                 cam_lookat=(0.06, -0.01, 0.03), title=None):
        self.model = model
        self.data = data
        self.stride = stride
        self._n = 0
        self.frames: list[np.ndarray] = []
        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.cam = mujoco.MjvCamera()
        self.cam.distance = cam_distance
        self.cam.azimuth = cam_azimuth
        self.cam.elevation = cam_elevation
        self.cam.lookat[:] = list(cam_lookat)
        self.title = title or "BRAILLE HANDS — tactile literacy in MuJoCo"
        self.hud = {"input": "", "decoded": "", "force": 0.0, "phase": "READ"}

    def __call__(self, rig):
        self._n += 1
        if self._n % self.stride:
            return
        self.hud["force"] = rig.touch_force()
        self.capture()

    def capture(self):
        self.renderer.update_scene(self.data, camera=self.cam)
        px = self.renderer.render()
        self.frames.append(self._overlay(px))

    def _overlay(self, px: np.ndarray) -> np.ndarray:
        if not _HAVE_PIL:
            return px
        img = Image.fromarray(px)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, img.width, 64], fill=(12, 12, 16))
        d.text((16, 10), self.title, fill=(235, 235, 240))
        d.text((16, 36),
                f"{self.hud['phase']}   input: {self.hud['input']!r}   "
                f"decoded: {self.hud['decoded']!r}",
                fill=(120, 200, 255))
        bar = min(int(self.hud["force"] * 400), 240)
        d.rectangle([img.width - 270, 24, img.width - 270 + bar, 40],
                    fill=(95, 230, 140))
        d.text((img.width - 270, 4), "tactile force", fill=(200, 200, 200))
        return np.asarray(img)

    def save(self, path: str, fps: int = 30):
        import imageio.v2 as imageio

        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with imageio.get_writer(path, fps=fps, codec="libx264",
                                quality=8, macro_block_size=8) as w:
            for f in self.frames:
                w.append_data(f)
        return path

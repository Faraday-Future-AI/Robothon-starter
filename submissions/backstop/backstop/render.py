"""Offscreen rendering for the demo video."""

from __future__ import annotations

import mujoco
import numpy as np


class SceneRenderer:
    """A reusable offscreen renderer for one camera size."""

    def __init__(self, scene, width: int = 960, height: int = 540, fog: bool = False):
        self.cell = scene
        self.width = width
        self.height = height
        self.renderer = mujoco.Renderer(scene.model, height=height, width=width)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = bool(fog)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_HAZE] = bool(fog)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = True

    def frame(self, camera: str | int = "cinematic") -> np.ndarray:
        self.renderer.update_scene(self.cell.data, camera=camera)
        return self.renderer.render()

    def close(self) -> None:
        self.renderer.close()


def save_png(path: str, rgb: np.ndarray) -> None:
    """Write an RGB array to a PNG without pulling in an image library."""
    import struct
    import zlib

    height, width = rgb.shape[:2]
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(height))

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        )

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6))
    png += chunk(b"IEND", b"")
    with open(path, "wb") as fh:
        fh.write(png)

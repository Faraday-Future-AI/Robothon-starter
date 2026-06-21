"""High-level surgical scene configuration."""

from __future__ import annotations

from pathlib import Path
import mujoco
import numpy as np

from .robot import build_scene_model, MANAGERIE_MISSING, PANDA_DIR, ALLEGRO_DIR
from .tissue import DeformableTissue


class SurgicalScene:
    """Owns the MuJoCo model, data, renderer, and all scene elements."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        include_robot: bool = True,
    ):
        if MANAGERIE_MISSING:
            raise RuntimeError(
                "MuJoCo Menagerie models not found.\n"
                "Run: python setup.py"
            )

        self.width = width
        self.height = height

        # Build the scene model programmatically
        self.model = build_scene_model()
        self.data = mujoco.MjData(self.model)
        self._renderer_available = True
        try:
            self.renderer = mujoco.Renderer(self.model, width=width, height=height)
        except Exception:
            self.renderer = None
            self._renderer_available = False
        self.tissue = DeformableTissue(self.model, self.data)

        # Camera tracking
        self.camera = mujoco.MjvCamera()
        self._active_camera = "cam_overhead"
        self._set_camera(self._active_camera)

        # Option viewer options
        self.opt = mujoco.MjvOption()

    def _set_camera(self, name: str) -> None:
        """Position the camera to a named scene camera (FIXED) or free."""
        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if cam_id >= 0:
            self.camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
            self.camera.fixedcamid = cam_id
        else:
            self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            self.camera.lookat[:] = (0.45, 0.0, 0.35)
            self.camera.distance = 0.8
            self.camera.azimuth = 120.0
            self.camera.elevation = -25.0
        self._active_camera = name

    def set_camera(self, name: str) -> None:
        self._set_camera(name)

    def set_free_camera(
        self,
        lookat: tuple[float, float, float] = (0.5, 0.0, 0.35),
        distance: float = 0.8,
        azimuth: float = 120.0,
        elevation: float = -25.0,
    ) -> None:
        """Configure a free camera with lookat / distance / azimuth / elevation."""
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:] = lookat
        self.camera.distance = distance
        self.camera.azimuth = azimuth
        self.camera.elevation = elevation
        self._active_camera = "free"

    def reset(self) -> None:
        """Reset the simulation to a default state."""
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def step(self, nsteps: int = 1) -> None:
        """Advance the simulation by *nsteps* (each at model.opt.timestep)."""
        for _ in range(nsteps):
            mujoco.mj_step(self.model, self.data)

    @property
    def renderer_available(self) -> bool:
        """Return True if the MuJoCo 3D renderer is available."""
        return self._renderer_available

    def render(self) -> np.ndarray:
        """Render the current scene and return an RGBA image.

        Returns a black frame if the renderer is unavailable.
        Callers should check ``renderer_available`` and fall back to
        ``render_schematic`` from run.py when needed.
        """
        if not self._renderer_available:
            return np.zeros((self.height, self.width, 4), dtype=np.uint8)
        self.renderer.update_scene(self.data, camera=self.camera, scene_option=self.opt)
        return self.renderer.render().copy()

    def close(self) -> None:
        if self._renderer_available and self.renderer is not None:
            self.renderer.close()

    def body_pos(self, name: str) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            return np.zeros(3)
        return self.data.xpos[bid].copy()

    @property
    def needle_pos(self) -> np.ndarray:
        return self.body_pos("needle")

    @property
    def time(self) -> float:
        return float(self.data.time)

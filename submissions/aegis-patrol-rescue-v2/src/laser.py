"""Laser visualizer — drive the laser_beam geom's rgba from the FSM state.

This is the centerpiece of v2's visual novelty. The laser color reflects
the FSM state in real time, providing an at-a-glance indicator of the
robot's intent that complements the HUD text overlay.

Color mapping (also exported by src.fsm.STATE_COLORS):
    PATROL  -> green
    SCAN    -> cyan
    DETECT  -> yellow
    ASSESS  -> orange
    RESPOND -> red
    REPORT  -> purple

The color is smoothed via a first-order lag so transitions are visually
fluid rather than abrupt.
"""
from __future__ import annotations

import numpy as np

import mujoco

from .fsm import STATE_COLORS


class LaserVisualizer:
    """Drive the laser_beam geom's rgba from the FSM state with smoothing."""

    def __init__(self, model: mujoco.MjModel, geom_name: str = "laser_beam",
                 smoothing: float = 0.15):
        self.geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        if self.geom_id < 0:
            raise ValueError(f"Geom {geom_name!r} not found in model")
        # Cache a reference to the per-geom rgba array.
        self._rgba = model.geom_rgba[self.geom_id]
        self.smoothing = smoothing
        # Initialize to the PATROL color so first frame is sensible.
        self._current = np.array(STATE_COLORS["PATROL"], dtype=np.float32)

    def update(self, state_name: str) -> None:
        """Update the laser color based on the current FSM state.

        `state_name` is the string value of the enum (e.g. "PATROL").
        """
        target = np.array(STATE_COLORS.get(state_name, STATE_COLORS["PATROL"]),
                          dtype=np.float32)
        # First-order lag toward target — smooth visual transitions.
        self._current += (target - self._current) * self.smoothing
        self._rgba[:] = self._current

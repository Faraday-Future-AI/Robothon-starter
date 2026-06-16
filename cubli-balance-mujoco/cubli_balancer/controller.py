from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class BalanceConfig:
    tilt_gain: float = 300.0
    rate_gain: float = 0.0
    wheel_damping: float = 0.0
    max_torque: float = 18.0
    reaction_sign: float = 1.0


class ReactionWheelController:
    """Simple stabilizing controller for the first MuJoCo prototype.

    This is intentionally small: it gives us a clean baseline before adding
    self-righting, mode switching, or learned policies.
    """

    def __init__(self, config: BalanceConfig | None = None) -> None:
        self.config = config or BalanceConfig()

    def torque(self, tilt_axis_body: np.ndarray, angular_velocity_body: np.ndarray, wheel_velocity: np.ndarray) -> np.ndarray:
        cfg = self.config
        body_torque = -(cfg.tilt_gain * tilt_axis_body + cfg.rate_gain * angular_velocity_body)
        wheel_torque = cfg.reaction_sign * body_torque - cfg.wheel_damping * wheel_velocity
        raw = wheel_torque
        return np.clip(raw, -cfg.max_torque, cfg.max_torque)


def estimate_tilt_axis(rotation_matrix: np.ndarray, target_axis_body: np.ndarray) -> np.ndarray:
    """Return the world-axis correction needed to align target body axis upward."""

    target_world = rotation_matrix @ target_axis_body
    world_z = np.array([0.0, 0.0, 1.0])
    return np.cross(target_world, world_z)

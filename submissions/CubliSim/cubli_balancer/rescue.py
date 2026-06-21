from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .controller import BalanceConfig, ReactionWheelController, estimate_tilt_axis
from .state import CORNER_AXIS_BODY, target_alignment_error
from .story import CONTACT_CORNER_BODY, REACTION_WHEEL_INERTIA, rotation_matrix, set_platform_angle


MAGNETIC_DOCK_NAME = "magnetic_dock"


@dataclass(frozen=True)
class RescueConfig:
    tilt_gain: float = 300.0
    rate_gain: float = 0.0
    wheel_damping: float = 0.0
    max_torque: float = 18.0
    reaction_sign: float = 1.0


@dataclass
class RescueSample:
    time: float
    platform_deg: float
    pointing_error_deg: float
    body_rate: float
    wheel_momentum: float
    control_effort: float
    dock_error_mm: float
    payload_accel_g: float


def rescue_controller(config: RescueConfig | None = None) -> ReactionWheelController:
    cfg = config or RescueConfig()
    return ReactionWheelController(
        BalanceConfig(
            tilt_gain=cfg.tilt_gain,
            rate_gain=cfg.rate_gain,
            wheel_damping=cfg.wheel_damping,
            max_torque=cfg.max_torque,
            reaction_sign=cfg.reaction_sign,
        )
    )


def enable_magnetic_dock(model: mujoco.MjModel, data: mujoco.MjData) -> int:
    """Enable a ball-joint-like magnetic dock at the Cubli support corner."""

    eq_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, MAGNETIC_DOCK_NAME)
    if eq_id < 0:
        raise RuntimeError(f"Missing equality constraint: {MAGNETIC_DOCK_NAME}")
    model.eq_data[eq_id, 0:3] = CONTACT_CORNER_BODY
    model.eq_data[eq_id, 3:6] = np.zeros(3)
    data.eq_active[eq_id] = True
    mujoco.mj_forward(model, data)
    return eq_id


def dock_error_mm(data: mujoco.MjData, cube_rotation: np.ndarray) -> float:
    cube_anchor = data.qpos[0:3] + cube_rotation @ CONTACT_CORNER_BODY
    platform_anchor = data.mocap_pos[0]
    return float(np.linalg.norm(cube_anchor - platform_anchor) * 1000.0)


def rescue_control_step(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    controller: ReactionWheelController,
    platform_deg: float,
) -> RescueSample:
    set_platform_angle(data, platform_deg)
    orientation = data.sensor("cube_orientation").data.copy()
    rotation = rotation_matrix(mujoco, orientation)
    tilt_axis_world = estimate_tilt_axis(rotation, CORNER_AXIS_BODY)
    tilt_axis_body = rotation.T @ tilt_axis_world
    body_rate_body = data.sensor("cube_gyro").data.copy()
    wheel_rate = data.qvel[6:9].copy()
    data.ctrl[:] = controller.torque(tilt_axis_body, body_rate_body, wheel_rate)

    return RescueSample(
        time=float(data.time),
        platform_deg=float(platform_deg),
        pointing_error_deg=target_alignment_error(rotation),
        body_rate=float(np.linalg.norm(data.qvel[3:6])),
        wheel_momentum=float(np.linalg.norm(wheel_rate * REACTION_WHEEL_INERTIA)),
        control_effort=float(np.linalg.norm(data.ctrl)),
        dock_error_mm=dock_error_mm(data, rotation),
        payload_accel_g=float(np.linalg.norm(data.sensor("payload_accel").data) / 9.81),
    )

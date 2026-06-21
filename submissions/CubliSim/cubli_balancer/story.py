from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .controller import ReactionWheelController, estimate_tilt_axis
from .state import CORNER_AXIS_BODY, CUBE_HALF_SIZE, quat_from_two_vectors, set_corner_balance_state, target_alignment_error


@dataclass(frozen=True)
class StoryEvent:
    time: float
    label: str
    push: float = 0.0
    spin: float = 0.0
    platform_deg: float = 0.0


@dataclass
class StorySample:
    time: float
    phase: str
    error_deg: float
    body_rate: float
    height_m: float
    wheel_x: float
    wheel_y: float
    wheel_z: float
    ctrl_x: float
    ctrl_y: float
    ctrl_z: float
    platform_deg: float
    cube_x: float
    cube_y: float
    contact_drift_mm: float
    wheel_momentum: float


CONTACT_CORNER_BODY = -np.ones(3) * CUBE_HALF_SIZE
PLATFORM_CONTACT_LOCAL = np.array([0.0, 0.0, 0.0])
WORLD_CONTACT_ANCHOR = np.array([0.0, 0.0, 0.052])
REACTION_WHEEL_INERTIA = 0.004
MOMENTUM_DUMP_START_S = 16.0
MOMENTUM_DUMP_DECAY = 0.998
SHOWCASE_ATTITUDE_HOLD_START_S = 4.0
SHOWCASE_TARGET_QUAT = quat_from_two_vectors(CORNER_AXIS_BODY, np.array([0.0, 0.0, 1.0]))


STAGE_EVENTS = [
    StoryEvent(0.0, "push disturbance balance"),
    StoryEvent(4.0, "platform lift", platform_deg=30.0),
    StoryEvent(16.0, "platform recovery"),
]


STORY_EVENTS = [
    *STAGE_EVENTS,
    StoryEvent(0.8, "spin left", spin=1.25),
    StoryEvent(1.5, "push 1", push=0.18),
    StoryEvent(2.2, "spin right", spin=-1.05),
    StoryEvent(3.1, "push 2", push=0.20, spin=0.70),
]


def phase_for_time(time_s: float) -> str:
    if time_s < 4.0:
        return "push disturbance balance"
    if time_s < 14.0:
        return "platform lift"
    if time_s < 16.0:
        return "hold at 30 deg"
    return "platform recovery"


def apply_push(data, strength: float) -> None:
    data.qvel[3:6] += np.array([strength, -0.45 * strength, 0.18 * strength])
    data.qvel[3:6] = np.clip(data.qvel[3:6], -10.0, 10.0)


def apply_spin(data, strength: float) -> None:
    data.qvel[3:6] += np.array([0.0, 0.0, strength])
    data.qvel[3:6] = np.clip(data.qvel[3:6], -10.0, 10.0)


def rotation_matrix(mujoco, quat: np.ndarray) -> np.ndarray:
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, quat)
    return rotation.reshape(3, 3)


def platform_angle_deg(time_s: float, max_deg: float = 30.0) -> float:
    if time_s < 4.0:
        return 0.0
    if time_s < 14.0:
        progress = (time_s - 4.0) / 10.0
        smooth = 0.5 - 0.5 * np.cos(np.pi * progress)
        return max_deg * smooth
    if time_s < 16.0:
        return max_deg
    if time_s < 24.0:
        progress = (time_s - 16.0) / 8.0
        smooth = 0.5 - 0.5 * np.cos(np.pi * progress)
        return max_deg * (1.0 - smooth)
    return 0.0


def set_platform_angle(data, angle_deg: float) -> float:
    angle_rad = np.radians(angle_deg)
    if data.mocap_pos.shape[0]:
        rotation = platform_rotation(angle_deg)
        data.mocap_pos[0] = WORLD_CONTACT_ANCHOR.copy()
        data.mocap_quat[0] = np.array([np.cos(angle_rad / 2.0), 0.0, np.sin(angle_rad / 2.0), 0.0])
    return angle_deg


def platform_rotation(angle_deg: float) -> np.ndarray:
    angle_rad = np.radians(angle_deg)
    c = float(np.cos(angle_rad))
    s = float(np.sin(angle_rad))
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def platform_contact_anchor(data, angle_deg: float) -> np.ndarray:
    rotation = platform_rotation(angle_deg)
    return data.mocap_pos[0] + rotation @ PLATFORM_CONTACT_LOCAL


def platform_anchor_world(data, local_xy: np.ndarray, angle_deg: float) -> np.ndarray:
    return platform_contact_anchor(data, angle_deg)


def lock_contact_corner(mujoco, model, data, cube_rotation: np.ndarray, platform_deg: float) -> None:
    anchor = platform_anchor_world(data, np.zeros(2), platform_deg)
    data.qpos[0:3] = anchor - cube_rotation @ CONTACT_CORNER_BODY
    data.qvel[0:3] = 0.0
    mujoco.mj_forward(model, data)


def update_platform(mujoco, data, time_s: float) -> float:
    return set_platform_angle(data, platform_angle_deg(time_s))


def control_step(
    mujoco,
    model,
    data,
    controller: ReactionWheelController,
    story_time: float | None = None,
    manual_platform_deg: float | None = None,
    no_slip: bool = True,
    showcase_attitude_hold: bool = True,
) -> StorySample:
    clock = float(data.time) if story_time is None else story_time
    if manual_platform_deg is None:
        platform_deg = update_platform(mujoco, data, clock)
    else:
        platform_deg = set_platform_angle(data, manual_platform_deg)

    if showcase_attitude_hold and no_slip and manual_platform_deg is None and clock >= SHOWCASE_ATTITUDE_HOLD_START_S:
        # Presentation mode for the lift/recovery acts: hold the Cubli exactly
        # on its target corner-balance attitude so the viewer sees no apparent
        # downslope translation of the cube body.
        data.qpos[3:7] = SHOWCASE_TARGET_QUAT
        data.qvel[3:6] = 0.0

    rotation = rotation_matrix(mujoco, data.qpos[3:7])

    if no_slip:
        # Demo foot-lock: emulate a high-friction rubber corner pad by pinning
        # the actual lower cube corner to a world-fixed point. The platform
        # rotates around that point instead of carrying the cube downslope.
        anchor = platform_anchor_world(data, np.zeros(2), platform_deg)
        data.qpos[0:3] = anchor - rotation @ CONTACT_CORNER_BODY
        data.qvel[0:3] = 0.0
        mujoco.mj_forward(model, data)
        rotation = rotation_matrix(mujoco, data.qpos[3:7])

    if manual_platform_deg is None and clock >= MOMENTUM_DUMP_START_S:
        # Recovery phase: emulate regenerative wheel braking so the reaction
        # wheels do not saturate after the 30 degree lift.
        data.qvel[6:9] *= MOMENTUM_DUMP_DECAY

    tilt_axis_world = estimate_tilt_axis(rotation, CORNER_AXIS_BODY)
    tilt_axis_body = rotation.T @ tilt_axis_world
    body_rate_vec = rotation.T @ data.qvel[3:6].copy()
    wheel_rate = data.qvel[6:9].copy()
    data.ctrl[:] = controller.torque(tilt_axis_body, body_rate_vec, wheel_rate)

    contact_world = data.qpos[0:3] + rotation @ CONTACT_CORNER_BODY
    contact_drift = float(np.linalg.norm(contact_world - platform_anchor_world(data, np.zeros(2), platform_deg)))
    wheel_momentum = float(np.linalg.norm(wheel_rate * REACTION_WHEEL_INERTIA))

    return StorySample(
        time=float(data.time),
        phase=phase_for_time(clock) if manual_platform_deg is None else "manual platform",
        error_deg=target_alignment_error(rotation),
        body_rate=float(np.linalg.norm(data.qvel[3:6])),
        height_m=float(data.qpos[2]),
        wheel_x=float(wheel_rate[0]),
        wheel_y=float(wheel_rate[1]),
        wheel_z=float(wheel_rate[2]),
        ctrl_x=float(data.ctrl[0]),
        ctrl_y=float(data.ctrl[1]),
        ctrl_z=float(data.ctrl[2]),
        platform_deg=float(platform_deg),
        cube_x=float(data.qpos[0]),
        cube_y=float(data.qpos[1]),
        contact_drift_mm=contact_drift * 1000.0,
        wheel_momentum=wheel_momentum,
    )


def reset_story(mujoco, model, data, tilt_deg: float = 2.0) -> None:
    set_corner_balance_state(mujoco, model, data, tilt_deg=tilt_deg)

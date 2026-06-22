from __future__ import annotations

import enum
import math
from dataclasses import dataclass

import numpy as np

from .config import ControllerConfig


class ControllerState(str, enum.Enum):
    APPROACH = "APPROACH"
    PRELOAD = "PRELOAD"
    SEARCH = "SEARCH"
    TRANSLATION_ALIGN = "TRANSLATION_ALIGN"
    ROTATION_ALIGN = "ROTATION_ALIGN"
    INSERT = "INSERT"
    JAM_BACKOFF = "JAM_BACKOFF"
    SEAT_VERIFY = "SEAT_VERIFY"
    COMPLETE = "COMPLETE"
    FAIL = "FAIL"


@dataclass(frozen=True)
class ControllerObservation:
    """Controller-visible observation boundary; no socket-pose or raw sensordata fields."""

    time_s: float
    stage_qpos: tuple[float, float, float, float, float, float]
    stage_qvel: tuple[float, float, float, float, float, float]
    compliance_qpos: tuple[float, float, float, float, float, float]
    compliance_qvel: tuple[float, float, float, float, float, float]
    touch_left_n: float
    touch_right_n: float
    touch_top_n: float
    touch_bottom_n: float
    wrist_force: tuple[float, float, float]
    wrist_torque: tuple[float, float, float]
    actuator_force: tuple[float, float, float]
    connector_contact_count: int
    estimated_insertion_m: float
    finite: bool

    @property
    def touch_sum_n(self) -> float:
        return self.touch_left_n + self.touch_right_n + self.touch_top_n + self.touch_bottom_n

    @property
    def wrist_force_norm_n(self) -> float:
        return float(math.sqrt(sum(v * v for v in self.wrist_force)))

    @property
    def wrist_torque_norm_nm(self) -> float:
        return float(math.sqrt(sum(v * v for v in self.wrist_torque)))


@dataclass
class ControllerCommand:
    ctrl: np.ndarray
    state: ControllerState
    event: str = ""


class RateLimiter:
    def __init__(self, limits: tuple[float, float, float, float, float, float]):
        self.limits = np.array(limits, dtype=float)

    def apply(self, previous: np.ndarray, target: np.ndarray) -> np.ndarray:
        delta = np.clip(target - previous, -self.limits, self.limits)
        return previous + delta


class BaseController:
    name = "BaseController"

    def __init__(self, config: ControllerConfig):
        self.config = config
        self.state = ControllerState.APPROACH
        self.last_event = "init"
        self.recovery_count = 0
        self.search_distance_m = 0.0
        self.soft_backoff_count = 0
        self._last_ctrl = np.array([-0.020, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
        self._rate = RateLimiter(
            (
                config.max_delta_x_m,
                config.max_delta_y_m,
                config.max_delta_z_m,
                config.max_delta_roll_rad,
                config.max_delta_pitch_rad,
                config.max_delta_yaw_rad,
            )
        )

    def reset(self) -> None:
        self.state = ControllerState.APPROACH
        self.last_event = "reset"
        self.recovery_count = 0
        self.search_distance_m = 0.0
        self.soft_backoff_count = 0
        self._last_ctrl = np.array([-0.020, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)

    def step(self, obs: ControllerObservation) -> ControllerCommand:
        raise NotImplementedError

    def _clip_target(self, target: np.ndarray) -> np.ndarray:
        clipped = target.copy()
        clipped[0] = float(np.clip(clipped[0], -0.025, 0.075))
        clipped[1] = float(np.clip(clipped[1], -0.014, 0.014))
        clipped[2] = float(np.clip(clipped[2], -0.014, 0.014))
        clipped[3] = float(np.clip(clipped[3], -0.18, 0.18))
        clipped[4] = float(np.clip(clipped[4], -0.16, 0.16))
        clipped[5] = float(np.clip(clipped[5], -0.22, 0.22))
        return clipped

    def _command(
        self,
        x: float,
        y: float,
        z: float,
        roll: float = 0.0,
        pitch: float = 0.0,
        yaw: float = 0.0,
        event: str = "",
    ) -> ControllerCommand:
        target = self._clip_target(np.array([x, y, z, roll, pitch, yaw], dtype=float))
        ctrl = self._rate.apply(self._last_ctrl, target)
        ctrl = self._clip_target(ctrl)
        self._last_ctrl = ctrl.copy()
        if event:
            self.last_event = event
        return ControllerCommand(ctrl=ctrl, state=self.state, event=event)


class OpenLoopBaseline(BaseController):
    name = "OpenLoopBaseline"

    def step(self, obs: ControllerObservation) -> ControllerCommand:
        if obs.time_s < 0.55:
            self.state = ControllerState.APPROACH
            alpha = obs.time_s / 0.55
            x = -0.020 * (1.0 - alpha) + self.config.approach_x_m * alpha
        elif obs.time_s < 1.35:
            self.state = ControllerState.PRELOAD
            alpha = (obs.time_s - 0.55) / 0.80
            x = self.config.approach_x_m * (1.0 - alpha) + self.config.contact_x_m * alpha
        elif obs.time_s < 4.85:
            self.state = ControllerState.INSERT
            alpha = (obs.time_s - 1.35) / 3.50
            x = self.config.contact_x_m * (1.0 - alpha) + self.config.seat_x_m * alpha
        else:
            self.state = ControllerState.SEAT_VERIFY
            x = self.config.seat_x_m
        return self._command(x=x, y=0.0, z=0.0)


def _raster_points(radius: float, step: float) -> list[tuple[float, float]]:
    edge = min(radius, 2.0 * step)
    values = (0.0, step, -step, edge, -edge)
    points: list[tuple[float, float]] = [(0.0, 0.0)]
    for r in (step, edge):
        ring = [(y, z) for y in values for z in values if max(abs(y), abs(z)) == r]
        ring.sort(key=lambda p: (math.atan2(p[1], p[0]) + 2.0 * math.pi) % (2.0 * math.pi))
        points.extend((float(y), float(z)) for y, z in ring)
    dedup: list[tuple[float, float]] = []
    for point in points:
        if point not in dedup:
            dedup.append(point)
    return dedup


class BlindTactileController(BaseController):
    name = "BlindTactileController"

    def __init__(self, config: ControllerConfig):
        super().__init__(config)
        self.points = _raster_points(config.search_radius_m, config.search_step_m)
        self.point_index = 0
        self.active_y = 0.0
        self.active_z = 0.0
        self.pitch_cmd = 0.0
        self.yaw_cmd = 0.0
        self.insert_start_time = 0.0
        self.state_start_time = 0.0
        self.last_progress = 0.0
        self.backoff_until = 0.0
        self.cycle_count = 0

    def reset(self) -> None:
        super().reset()
        self.point_index = 0
        self.active_y = 0.0
        self.active_z = 0.0
        self.pitch_cmd = 0.0
        self.yaw_cmd = 0.0
        self.insert_start_time = 0.0
        self.state_start_time = 0.0
        self.last_progress = 0.0
        self.backoff_until = 0.0
        self.cycle_count = 0

    def _transition(self, state: ControllerState, time_s: float, event: str) -> str:
        if state != self.state:
            self.state = state
            self.state_start_time = time_s
            return event
        return ""

    def _advance_search_point(self, reason: str) -> str:
        previous = (self.active_y, self.active_z)
        next_index = (self.point_index + 1) % len(self.points)
        if next_index == 0:
            self.cycle_count += 1
        self.point_index = next_index
        self.active_y, self.active_z = self.points[self.point_index]
        self.search_distance_m += math.hypot(self.active_y - previous[0], self.active_z - previous[1])
        self.recovery_count += 1
        return f"{reason}:search_index={self.point_index}"

    def _touch_correction(self, obs: ControllerObservation) -> tuple[float, float]:
        lateral = self.config.touch_gain * (obs.touch_right_n - obs.touch_left_n)
        vertical = self.config.touch_gain * (obs.touch_bottom_n - obs.touch_top_n)
        lateral -= self.config.deflection_gain * obs.compliance_qpos[1]
        vertical -= self.config.deflection_gain * obs.compliance_qpos[2]
        return (float(np.clip(lateral, -0.0018, 0.0018)), float(np.clip(vertical, -0.0018, 0.0018)))

    def _rotation_correction(self, obs: ControllerObservation) -> tuple[float, float]:
        # Wrench is local to the wrist sensor; signs are calibrated by diagnostic sweeps.
        if obs.touch_sum_n < 0.25 and obs.wrist_force_norm_n < 4.0:
            return (0.0, 0.0)
        pitch_delta = -0.004 * obs.wrist_torque[1] - 0.035 * obs.compliance_qpos[4]
        yaw_delta = 0.004 * obs.wrist_torque[2] - 0.045 * obs.compliance_qpos[5]
        return (float(np.clip(pitch_delta, -0.0025, 0.0025)), float(np.clip(yaw_delta, -0.0030, 0.0030)))

    def _yaw_target(self) -> float:
        return float(np.clip(self.yaw_cmd - 10.0 * self.active_y, -0.13, 0.13))

    def _pitch_target(self) -> float:
        quadrant_bias = -3.2 * self.active_z if self.cycle_count == 0 else 0.0
        return float(np.clip(self.pitch_cmd + quadrant_bias, -0.09, 0.09))

    def _soft_blocked(self, obs: ControllerObservation) -> bool:
        return (
            obs.wrist_force_norm_n > self.config.soft_wrist_force_n
            or obs.wrist_torque_norm_nm > self.config.soft_wrist_torque_nm
        )

    def step(self, obs: ControllerObservation) -> ControllerCommand:
        event = ""
        if not obs.finite:
            event = self._transition(ControllerState.FAIL, obs.time_s, "nonfinite")
            return self._command(obs.stage_qpos[0], obs.stage_qpos[1], obs.stage_qpos[2], event=event)

        if self.state == ControllerState.APPROACH:
            if obs.time_s > 0.55:
                event = self._transition(ControllerState.PRELOAD, obs.time_s, "approach_complete")
            alpha = min(1.0, obs.time_s / 0.55)
            x = -0.020 * (1.0 - alpha) + self.config.approach_x_m * alpha
            return self._command(x=x, y=0.0, z=0.0, event=event)

        if self.state == ControllerState.PRELOAD:
            if self._soft_blocked(obs):
                self.soft_backoff_count += 1
                event = self._transition(ControllerState.JAM_BACKOFF, obs.time_s, "soft_force_preload")
                self.backoff_until = obs.time_s + 0.18
                return self._command(x=self.config.approach_x_m, y=self.active_y, z=self.active_z, event=event)
            if obs.touch_sum_n > 0.01 or obs.connector_contact_count > 0 or obs.time_s - self.state_start_time > 0.75:
                event = self._transition(ControllerState.SEARCH, obs.time_s, "preload_ready")
            alpha = min(1.0, (obs.time_s - self.state_start_time) / 0.75)
            x = self.config.approach_x_m * (1.0 - alpha) + self.config.contact_x_m * alpha
            return self._command(x=x, y=self.active_y, z=self.active_z, pitch=self._pitch_target(), yaw=self._yaw_target(), event=event)

        if self.state == ControllerState.SEARCH:
            if self._soft_blocked(obs):
                self.soft_backoff_count += 1
                event = self._transition(ControllerState.JAM_BACKOFF, obs.time_s, self._advance_search_point("soft_force_search"))
                self.backoff_until = obs.time_s + 0.18
                return self._command(x=self.config.approach_x_m, y=self.active_y, z=self.active_z, pitch=self._pitch_target(), yaw=self._yaw_target(), event=event)
            dy, dz = self._touch_correction(obs)
            if obs.time_s - self.state_start_time > 0.14:
                event = self._transition(ControllerState.TRANSLATION_ALIGN, obs.time_s, "search_sample_ready")
            return self._command(
                x=self.config.contact_x_m,
                y=self.active_y + dy,
                z=self.active_z + dz,
                pitch=self._pitch_target(),
                yaw=self._yaw_target(),
                event=event,
            )

        if self.state == ControllerState.TRANSLATION_ALIGN:
            if self._soft_blocked(obs):
                self.soft_backoff_count += 1
                event = self._transition(ControllerState.JAM_BACKOFF, obs.time_s, self._advance_search_point("soft_force_translate"))
                self.backoff_until = obs.time_s + 0.18
                return self._command(x=self.config.approach_x_m, y=self.active_y, z=self.active_z, pitch=self._pitch_target(), yaw=self._yaw_target(), event=event)
            dy, dz = self._touch_correction(obs)
            self.active_y = float(np.clip(0.90 * self.active_y + dy, -0.011, 0.011))
            self.active_z = float(np.clip(0.90 * self.active_z + dz, -0.011, 0.011))
            if obs.time_s - self.state_start_time > 0.16:
                event = self._transition(ControllerState.ROTATION_ALIGN, obs.time_s, "translation_balanced")
            return self._command(x=self.config.contact_x_m, y=self.active_y, z=self.active_z, pitch=self._pitch_target(), yaw=self._yaw_target(), event=event)

        if self.state == ControllerState.ROTATION_ALIGN:
            if self._soft_blocked(obs):
                self.soft_backoff_count += 1
                event = self._transition(ControllerState.JAM_BACKOFF, obs.time_s, self._advance_search_point("soft_force_rotate"))
                self.backoff_until = obs.time_s + 0.18
                return self._command(x=self.config.approach_x_m, y=self.active_y, z=self.active_z, pitch=self._pitch_target(), yaw=self._yaw_target(), event=event)
            dpitch, dyaw = self._rotation_correction(obs)
            self.pitch_cmd = float(np.clip(self.pitch_cmd + dpitch, -0.09, 0.09))
            self.yaw_cmd = float(np.clip(self.yaw_cmd + dyaw, -0.13, 0.13))
            if obs.time_s - self.state_start_time > 0.18:
                self.insert_start_time = obs.time_s
                self.last_progress = obs.estimated_insertion_m
                event = self._transition(ControllerState.INSERT, obs.time_s, "rotation_balanced")
            return self._command(x=self.config.contact_x_m, y=self.active_y, z=self.active_z, pitch=self._pitch_target(), yaw=self._yaw_target(), event=event)

        if self.state == ControllerState.INSERT:
            if self._soft_blocked(obs):
                self.soft_backoff_count += 1
                event = self._transition(ControllerState.JAM_BACKOFF, obs.time_s, self._advance_search_point("soft_force_insert"))
                self.backoff_until = obs.time_s + 0.22
                return self._command(x=self.config.approach_x_m, y=self.active_y, z=self.active_z, pitch=self._pitch_target(), yaw=self._yaw_target(), event=event)
            if obs.time_s - self.insert_start_time > 0.55 and obs.estimated_insertion_m < self.last_progress + 0.004:
                event = self._transition(ControllerState.JAM_BACKOFF, obs.time_s, self._advance_search_point("stalled_insert_progress"))
                self.backoff_until = obs.time_s + 0.20
                return self._command(x=self.config.approach_x_m, y=self.active_y, z=self.active_z, pitch=self._pitch_target(), yaw=self._yaw_target(), event=event)
            progress = min(1.0, (obs.time_s - self.insert_start_time) / 1.55)
            x = self.config.contact_x_m * (1.0 - progress) + self.config.seat_x_m * progress
            dy, dz = self._touch_correction(obs)
            dpitch, dyaw = self._rotation_correction(obs)
            self.pitch_cmd = float(np.clip(self.pitch_cmd + 0.35 * dpitch, -0.09, 0.09))
            self.yaw_cmd = float(np.clip(self.yaw_cmd + 0.35 * dyaw, -0.13, 0.13))
            if progress >= 1.0:
                event = self._transition(ControllerState.SEAT_VERIFY, obs.time_s, "seat_depth_commanded")
            return self._command(
                x=x,
                y=self.active_y + 0.30 * dy,
                z=self.active_z + 0.30 * dz,
                pitch=self._pitch_target(),
                yaw=self._yaw_target(),
                event=event,
            )

        if self.state == ControllerState.JAM_BACKOFF:
            if obs.time_s >= self.backoff_until and obs.wrist_force_norm_n < 0.7 * self.config.soft_wrist_force_n:
                event = self._transition(ControllerState.SEARCH, obs.time_s, "backoff_unloaded")
                self.last_progress = obs.estimated_insertion_m
            return self._command(x=self.config.approach_x_m, y=self.active_y, z=self.active_z, pitch=self._pitch_target(), yaw=self._yaw_target(), event=event)

        if self.state == ControllerState.SEAT_VERIFY:
            if self._soft_blocked(obs):
                self.soft_backoff_count += 1
                event = self._transition(ControllerState.JAM_BACKOFF, obs.time_s, self._advance_search_point("soft_force_verify"))
                self.backoff_until = obs.time_s + 0.20
                return self._command(x=self.config.approach_x_m, y=self.active_y, z=self.active_z, pitch=self._pitch_target(), yaw=self._yaw_target(), event=event)
            if obs.time_s - self.state_start_time > 0.34:
                event = self._advance_search_point("verify_not_confirmed")
                self.state_start_time = obs.time_s
            self.pitch_cmd *= 0.92
            self.yaw_cmd *= 0.92
            return self._command(x=self.config.seat_x_m - 0.001, y=self.active_y, z=self.active_z, pitch=self._pitch_target(), yaw=self._yaw_target(), event=event)

        if self.state in (ControllerState.COMPLETE, ControllerState.FAIL):
            return self._command(x=self.config.seat_x_m - 0.002, y=self.active_y, z=self.active_z, pitch=self._pitch_target(), yaw=self._yaw_target())

        return self._command(x=self.config.approach_x_m, y=self.active_y, z=self.active_z, pitch=self._pitch_target(), yaw=self._yaw_target())

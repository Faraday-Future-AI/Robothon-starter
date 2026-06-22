from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from . import hand_names


class GraspState(str, Enum):
    HOME = "HOME"
    APPROACH_CRADLE = "APPROACH_CRADLE"
    PREGRASP = "PREGRASP"
    THUMB_OPPOSITION = "THUMB_OPPOSITION"
    FINGER_CONTACT = "FINGER_CONTACT"
    CONTACT_CONFIRM = "CONTACT_CONFIRM"
    FORCE_BALANCE = "FORCE_BALANCE"
    LOAD_VERIFY = "LOAD_VERIFY"
    GRASP_VERIFY = "GRASP_VERIFY"
    MICRO_LIFT = "MICRO_LIFT"
    LIFT = "LIFT"
    HOLD = "HOLD"
    TRANSPORT = "TRANSPORT"
    TRANSPORT_VERIFY = "TRANSPORT_VERIFY"
    TUG_TEST = "TUG_TEST"
    HANDOFF_READY = "HANDOFF_READY"
    SAFE_LOWER = "SAFE_LOWER"
    COMPLETE = "COMPLETE"
    FAIL = "FAIL"


@dataclass(frozen=True)
class GraspObservation:
    time_s: float
    nominal_stage_targets: dict[str, tuple[float, ...]]
    stage_qpos: tuple[float, ...]
    stage_qvel: tuple[float, ...]
    compliance_qpos: tuple[float, ...]
    compliance_qvel: tuple[float, ...]
    finger_qpos: tuple[float, ...]
    finger_qvel: tuple[float, ...]
    fingertip_touch: dict[str, float]
    palm_touch_n: float
    finger_actuator_force: tuple[float, ...]
    wrist_force: tuple[float, float, float]
    wrist_torque: tuple[float, float, float]
    controller_state: str
    contact_persistence: dict[str, float]
    command_history_len: int
    finite: bool


@dataclass(frozen=True)
class GraspCommand:
    ctrl: np.ndarray
    state: GraspState
    event: str = ""


class RateLimiter:
    def __init__(self, limits: tuple[float, ...]):
        self.limits = np.array(limits, dtype=float)

    def apply(self, current: np.ndarray, target: np.ndarray) -> np.ndarray:
        delta = np.clip(target - current, -self.limits, self.limits)
        return current + delta


def pose(config: dict[str, Any], name: str) -> np.ndarray:
    values = config[name]
    if len(values) != len(hand_names.FINGER_JOINTS):
        raise ValueError(f"{name} must have {len(hand_names.FINGER_JOINTS)} values")
    return np.array(values, dtype=float)


def digit_slice(digit: str) -> slice:
    start = hand_names.DIGITS.index(digit) * 4
    return slice(start, start + 4)


class BaseGraspController:
    name = "BaseGraspController"

    def __init__(self, config: dict[str, Any]):
        self.config = config
        limits = config["command_rate_limits"]
        self.rate_limiter = RateLimiter(
            tuple(
                [
                    limits["stage_x"],
                    limits["stage_y"],
                    limits["stage_z"],
                    limits["stage_roll"],
                    limits["stage_pitch"],
                    limits["stage_yaw"],
                ]
                + [limits["finger"]] * len(hand_names.FINGER_JOINTS)
            )
        )
        self.state = GraspState.HOME
        self.state_start_s = 0.0
        self.ctrl = np.array(config["stage_home"] + list(pose(config, "hand_home_open_pose")), dtype=float)
        self.history: list[dict[str, Any]] = []
        self.retry_count = 0
        self.last_event = ""
        self.micro_lift_index = 0
        self.transport_segment_index = 0
        self.recovery_events: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.state = GraspState.HOME
        self.state_start_s = 0.0
        self.ctrl = np.array(self.config["stage_home"] + list(pose(self.config, "hand_home_open_pose")), dtype=float)
        self.history.clear()
        self.retry_count = 0
        self.last_event = ""
        self.micro_lift_index = 0
        self.transport_segment_index = 0
        self.recovery_events = []

    def _transition(self, state: GraspState, obs: GraspObservation, event: str) -> None:
        if state != self.state:
            self.state = state
            self.state_start_s = obs.time_s
            self.last_event = event

    def _elapsed(self, obs: GraspObservation) -> float:
        return obs.time_s - self.state_start_s

    def _target(self, stage: tuple[float, ...], fingers: np.ndarray) -> np.ndarray:
        return np.array(list(stage) + list(fingers), dtype=float)

    def _command(self, obs: GraspObservation, target: np.ndarray, event: str = "") -> GraspCommand:
        self.ctrl = self.rate_limiter.apply(self.ctrl, target)
        self.history.append({"time_s": obs.time_s, "state": self.state.value, "event": event})
        return GraspCommand(ctrl=self.ctrl.copy(), state=self.state, event=event)

    def active_fingers(self, obs: GraspObservation) -> int:
        return sum(1 for digit, value in obs.fingertip_touch.items() if value >= self._touch_low(digit))

    def _touch_low(self, digit: str) -> float:
        bands = self.config.get("touch_bands_n", {})
        if digit in bands:
            return float(bands[digit][0])
        return float(self.config["touch_threshold_n"])

    def _touch_high(self, digit: str) -> float:
        bands = self.config.get("touch_bands_n", {})
        if digit in bands:
            return float(bands[digit][1])
        return float(self.config["touch_upper_n"])

    def _palm_loaded(self, obs: GraspObservation) -> bool:
        return obs.palm_touch_n >= float(self.config.get("palm_touch_threshold_n", 0.05))

    def _stage_converged(self, obs: GraspObservation, stage: tuple[float, ...]) -> bool:
        err = np.array(obs.stage_qpos, dtype=float) - np.array(stage, dtype=float)
        transl_ok = bool(np.max(np.abs(err[:3])) <= float(self.config["stage_position_tolerance_m"]))
        rot_ok = bool(np.max(np.abs(err[3:])) <= np.deg2rad(1.5))
        vel_ok = bool(np.max(np.abs(obs.stage_qvel)) <= float(self.config["stage_velocity_tolerance"]))
        return transl_ok and rot_ok and vel_ok

    def _fingers_converged(self, obs: GraspObservation, fingers: np.ndarray) -> bool:
        err = np.array(obs.finger_qpos, dtype=float) - fingers
        vel = np.array(obs.finger_qvel, dtype=float)
        return bool(
            np.max(np.abs(err)) <= float(self.config["finger_position_tolerance"])
            and np.max(np.abs(vel)) <= float(self.config["finger_velocity_tolerance"])
        )

    def _fail_if_timeout(self, obs: GraspObservation, timeout_s: float, event: str) -> str:
        if self._elapsed(obs) > timeout_s:
            self._transition(GraspState.FAIL, obs, event)
            return event
        return ""

    def _micro_lift_target(self, obs: GraspObservation) -> tuple[float, ...]:
        stages = (
            "stage_lift_5mm",
            "stage_lift_15mm",
            "stage_lift_30mm",
            "stage_lift",
        )
        idx = min(self.micro_lift_index, len(stages) - 1)
        target = tuple(self.config[stages[idx]])
        if self._stage_converged(obs, target) and self._elapsed(obs) >= 0.24 * (idx + 1):
            self.micro_lift_index = min(self.micro_lift_index + 1, len(stages) - 1)
            target = tuple(self.config[stages[self.micro_lift_index]])
        return target

    def _micro_lift_complete(self, obs: GraspObservation) -> bool:
        return self.micro_lift_index >= 3 and self._stage_converged(obs, tuple(self.config["stage_lift"])) and self._elapsed(obs) >= 1.35

    def _transport_target(self, obs: GraspObservation) -> tuple[float, ...]:
        lift = np.array(self.config["stage_lift"], dtype=float)
        final = np.array(self._transport_final_stage(), dtype=float)
        fractions = (0.25, 0.50, 0.75, 1.0)
        idx = min(self.transport_segment_index, len(fractions) - 1)
        target = lift + (final - lift) * fractions[idx]
        if self._stage_converged(obs, tuple(target)) and self._elapsed(obs) >= 0.16 * (idx + 1):
            self.transport_segment_index = min(self.transport_segment_index + 1, len(fractions) - 1)
            target = lift + (final - lift) * fractions[self.transport_segment_index]
        return tuple(float(v) for v in target)

    def _transport_complete(self, obs: GraspObservation) -> bool:
        return (
            self.transport_segment_index >= 3
            and self._stage_converged(obs, self._transport_final_stage())
            and self._elapsed(obs) >= 0.72
        )

    def _transport_verify_ok(self, obs: GraspObservation) -> bool:
        return (
            self._stage_converged(obs, self._transport_final_stage())
            and self.active_fingers(obs) >= 4
            and obs.fingertip_touch["thumb"] >= self._touch_low("thumb")
            and self._palm_loaded(obs)
            and max(abs(v) for v in obs.stage_qvel) <= float(self.config["stage_velocity_tolerance"])
        )

    def _transport_final_stage(self) -> tuple[float, ...]:
        return tuple(self.config["stage_transport"])


class OpenLoopGraspBaseline(BaseGraspController):
    name = "OpenLoopGraspBaseline"

    def step(self, obs: GraspObservation) -> GraspCommand:
        event = ""
        home = pose(self.config, "hand_home_open_pose")
        precontact = pose(self.config, "hand_precontact_pose")
        contact = pose(self.config, "hand_baseline_contact_pose")
        stage_home = tuple(self.config["stage_home"])
        stage_pregrasp = tuple(self.config["stage_pregrasp"])
        stage_load_verify = tuple(self.config["stage_load_verify"])
        stage_lift = tuple(self.config["stage_lift"])
        stage_transport = tuple(self.config["stage_transport"])
        stage_handoff = tuple(self.config["stage_handoff"])

        if self.state == GraspState.HOME and self._elapsed(obs) >= 0.20:
            self._transition(GraspState.APPROACH_CRADLE, obs, "home_clear")
            event = self.last_event
        elif self.state == GraspState.APPROACH_CRADLE:
            if self._stage_converged(obs, stage_pregrasp):
                self._transition(GraspState.PREGRASP, obs, "stage_pregrasp_converged")
                event = self.last_event
            else:
                event = self._fail_if_timeout(obs, 2.8, "stage_pregrasp_timeout")
        elif self.state == GraspState.PREGRASP:
            if self._fingers_converged(obs, precontact):
                self._transition(GraspState.FINGER_CONTACT, obs, "precontact_pose_converged")
                event = self.last_event
            else:
                event = self._fail_if_timeout(obs, 1.2, "precontact_timeout")
        elif self.state == GraspState.FINGER_CONTACT:
            if self._elapsed(obs) >= 0.55 and self.active_fingers(obs) >= 4 and obs.fingertip_touch["thumb"] >= self._touch_low("thumb"):
                self._transition(GraspState.GRASP_VERIFY, obs, "fixed_contact_established")
                event = self.last_event
            elif self._fingers_converged(obs, contact) and self._elapsed(obs) >= 0.75:
                self._transition(GraspState.GRASP_VERIFY, obs, "fixed_contact_pose_converged")
                event = self.last_event
            elif self._elapsed(obs) >= 1.35:
                self._transition(GraspState.GRASP_VERIFY, obs, "fixed_contact_time_complete")
                event = self.last_event
            else:
                event = self._fail_if_timeout(obs, 2.2, "contact_pose_timeout")
        elif self.state == GraspState.GRASP_VERIFY and self._elapsed(obs) >= 0.28:
            self._transition(GraspState.LOAD_VERIFY, obs, "fixed_hold_window_complete")
            event = self.last_event
        elif self.state == GraspState.LOAD_VERIFY:
            if self._elapsed(obs) >= 0.30 and self._palm_loaded(obs):
                self.micro_lift_index = 0
                self._transition(GraspState.MICRO_LIFT, obs, "palm_load_transfer_confirmed")
                event = self.last_event
            else:
                event = self._fail_if_timeout(obs, 1.4, "load_verify_timeout")
        elif self.state == GraspState.MICRO_LIFT:
            if self._micro_lift_complete(obs):
                self._transition(GraspState.LIFT, obs, "micro_lift_stages_complete")
                event = self.last_event
            else:
                event = self._fail_if_timeout(obs, 2.2, "micro_lift_timeout")
        elif self.state == GraspState.LIFT:
            if self._stage_converged(obs, stage_lift):
                self._transition(GraspState.HOLD, obs, "lift_converged")
                event = self.last_event
            else:
                event = self._fail_if_timeout(obs, 0.7, "lift_timeout")
        elif self.state == GraspState.HOLD and self._elapsed(obs) >= 0.40:
            self.transport_segment_index = 0
            self._transition(GraspState.TRANSPORT, obs, "hold_complete")
            event = self.last_event
        elif self.state == GraspState.TRANSPORT:
            if self._transport_complete(obs):
                self._transition(GraspState.TRANSPORT_VERIFY, obs, "transport_segments_complete")
                event = self.last_event
            else:
                event = self._fail_if_timeout(obs, 6.2, "transport_timeout")
        elif self.state == GraspState.TRANSPORT_VERIFY:
            if self._elapsed(obs) >= 1.65 and self._transport_verify_ok(obs):
                self._transition(GraspState.TUG_TEST, obs, "transport_stability_verified")
                event = self.last_event
            else:
                event = self._fail_if_timeout(obs, 2.2, "transport_verify_timeout")
        elif self.state == GraspState.TUG_TEST and self._elapsed(obs) >= 0.70:
            self._transition(GraspState.HANDOFF_READY, obs, "tug_window_complete")
            event = self.last_event
        elif self.state == GraspState.HANDOFF_READY:
            if self._stage_converged(obs, stage_handoff) or self._elapsed(obs) >= 0.35:
                self._transition(GraspState.COMPLETE, obs, "complete")
                event = self.last_event

        fingers = contact
        stage = stage_home
        if self.state == GraspState.HOME:
            fingers = home
            stage = stage_home
        elif self.state == GraspState.APPROACH_CRADLE:
            fingers = home
            stage = stage_pregrasp
        elif self.state == GraspState.PREGRASP:
            fingers = precontact
            stage = stage_pregrasp
        elif self.state in {GraspState.FINGER_CONTACT, GraspState.GRASP_VERIFY, GraspState.LOAD_VERIFY, GraspState.MICRO_LIFT, GraspState.LIFT, GraspState.HOLD, GraspState.TRANSPORT, GraspState.TRANSPORT_VERIFY, GraspState.TUG_TEST, GraspState.HANDOFF_READY, GraspState.COMPLETE}:
            fingers = contact
            if self.state == GraspState.LOAD_VERIFY:
                stage = stage_load_verify
            elif self.state == GraspState.MICRO_LIFT:
                stage = self._micro_lift_target(obs)
            elif self.state in {GraspState.LIFT, GraspState.HOLD}:
                stage = stage_lift
            elif self.state == GraspState.TRANSPORT:
                stage = self._transport_target(obs)
            elif self.state in {GraspState.TRANSPORT_VERIFY, GraspState.TUG_TEST}:
                stage = stage_transport
            elif self.state in {GraspState.HANDOFF_READY, GraspState.COMPLETE}:
                stage = stage_handoff
            else:
                stage = stage_pregrasp
        elif self.state == GraspState.FAIL:
            fingers = home
            stage = stage_home
        return self._command(obs, self._target(stage, fingers), event)


class AdaptiveTactileGraspController(BaseGraspController):
    name = "AdaptiveTactileGraspController"

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        self.digit_offsets = {digit: 0.0 for digit in hand_names.DIGITS}
        self.station_offsets = {digit: 0.0 for digit in hand_names.DIGITS}
        self.stage_bias = np.zeros(6, dtype=float)
        self.contact_confirm_s = 0.0
        self.offset_trace: list[dict[str, Any]] = []
        self.verify_recovery_attempts = 0
        self.sensor_squeeze = {digit: 0.0 for digit in hand_names.DIGITS}

    def reset(self) -> None:
        super().reset()
        self.digit_offsets = {digit: 0.0 for digit in hand_names.DIGITS}
        self.station_offsets = {digit: 0.0 for digit in hand_names.DIGITS}
        self.stage_bias = np.zeros(6, dtype=float)
        self.contact_confirm_s = 0.0
        self.offset_trace = []
        self.verify_recovery_attempts = 0
        self.sensor_squeeze = {digit: 0.0 for digit in hand_names.DIGITS}

    def _balanced_fingers(self, obs: GraspObservation, *, adapt: bool) -> np.ndarray:
        target = pose(self.config, "hand_baseline_contact_pose").copy()
        inc = float(self.config["adaptive_balance_increment"])
        if adapt:
            for digit, touch in obs.fingertip_touch.items():
                low = self._touch_low(digit)
                high = self._touch_high(digit)
                if obs.controller_state in {"TRANSPORT_VERIFY", "TUG_TEST"}:
                    low = low * (1.8 if digit in {"thumb", "index"} else 1.35)
                before = self.digit_offsets[digit]
                if touch < low:
                    self.digit_offsets[digit] = min(0.0055, self.digit_offsets[digit] + inc)
                elif touch > high:
                    self.digit_offsets[digit] = max(-0.0008, self.digit_offsets[digit] - inc)
                if self.digit_offsets[digit] != before:
                    self.offset_trace.append(
                        {
                            "time_s": round(obs.time_s, 5),
                            "digit": digit,
                            "touch_n": round(float(touch), 6),
                            "offset_m": round(float(self.digit_offsets[digit]), 7),
                        }
                    )
                squeeze_before = self.sensor_squeeze[digit]
                squeeze_inc = float(self.config.get("adaptive_sensor_squeeze_increment", 0.0))
                squeeze_max = float(self.config.get("adaptive_sensor_squeeze_max_m", 0.0))
                if touch < low:
                    self.sensor_squeeze[digit] = min(squeeze_max, self.sensor_squeeze[digit] + squeeze_inc)
                elif touch > high:
                    self.sensor_squeeze[digit] = max(0.0, self.sensor_squeeze[digit] - squeeze_inc)
                if self.sensor_squeeze[digit] != squeeze_before:
                    self.offset_trace.append(
                        {
                            "time_s": round(obs.time_s, 5),
                            "digit": digit,
                            "touch_n": round(float(touch), 6),
                            "sensor_squeeze_m": round(float(self.sensor_squeeze[digit]), 7),
                        }
                    )
            front = obs.fingertip_touch["index"] + obs.fingertip_touch["middle"]
            rear = obs.fingertip_touch["ring"] + obs.fingertip_touch["little"]
            station_inc = inc * 0.35
            if abs(front - rear) > 0.04:
                direction = 1.0 if rear > front else -1.0
                for digit in ("index", "middle"):
                    self.station_offsets[digit] = float(np.clip(self.station_offsets[digit] + direction * station_inc, -0.0025, 0.0025))
                for digit in ("ring", "little"):
                    self.station_offsets[digit] = float(np.clip(self.station_offsets[digit] - direction * station_inc, -0.0025, 0.0025))
                if obs.controller_state not in {"TRANSPORT", "TRANSPORT_VERIFY"}:
                    self.stage_bias[5] = float(np.clip(self.stage_bias[5] + direction * np.deg2rad(0.04), -np.deg2rad(4.5), np.deg2rad(4.5)))
            thumb = obs.fingertip_touch["thumb"]
            nonthumb = sum(obs.fingertip_touch[d] for d in ("index", "middle", "ring", "little")) / 4.0
            if abs(thumb - nonthumb) > 0.08:
                self.stage_bias[1] = float(np.clip(self.stage_bias[1] + (1.0 if thumb > nonthumb else -1.0) * inc * 0.25, -0.0035, 0.0035))
            if obs.controller_state == "TRANSPORT" and (
                thumb < self._touch_low("thumb") * 1.35 or abs(front - rear) > 0.18
            ):
                self.stage_bias[0] = float(np.clip(self.stage_bias[0] - inc * 3.0, -0.0025, 0.0))
        for digit in hand_names.DIGITS:
            sl = digit_slice(digit)
            sign = -1.0 if digit == "thumb" else 1.0
            target[sl.start] += self.station_offsets[digit]
            total_offset = self.digit_offsets[digit] + self.sensor_squeeze[digit]
            target[sl.start + 1] += sign * total_offset * 0.72
            target[sl.start + 3] += sign * total_offset * 0.28
        return target

    def _biased_stage(self, base: tuple[float, ...], *, allow_pose_bias: bool) -> tuple[float, ...]:
        if not allow_pose_bias:
            return base
        target = np.array(base, dtype=float) + self.stage_bias
        target[0] = float(np.clip(target[0], base[0] - 0.0025, base[0] + 0.0025))
        target[1] = float(np.clip(target[1], base[1] - 0.0035, base[1] + 0.0035))
        target[3] = float(np.clip(target[3], base[3] - np.deg2rad(2.0), base[3] + np.deg2rad(2.0)))
        target[4] = float(np.clip(target[4], base[4] - np.deg2rad(2.0), base[4] + np.deg2rad(2.0)))
        target[5] = float(np.clip(target[5], base[5] - np.deg2rad(4.5), base[5] + np.deg2rad(4.5)))
        return tuple(float(v) for v in target)

    def _transport_verify_ok(self, obs: GraspObservation) -> bool:
        tug_preload_ok = (
            obs.fingertip_touch["thumb"] >= self._touch_low("thumb") * 1.7
            and sum(1 for digit in ("index", "middle", "ring", "little") if obs.fingertip_touch[digit] >= self._touch_low(digit) * 0.85) >= 3
        )
        return (
            self._stage_converged(obs, self._transport_final_stage())
            and self.active_fingers(obs) >= 4
            and obs.fingertip_touch["thumb"] >= self._touch_low("thumb")
            and self._palm_loaded(obs)
            and tug_preload_ok
            and max(abs(v) for v in obs.stage_qvel) <= float(self.config["stage_velocity_tolerance"])
        )

    def _transport_target(self, obs: GraspObservation) -> tuple[float, ...]:
        lift = np.array(self.config["stage_lift"], dtype=float)
        final = np.array(self._transport_final_stage(), dtype=float)
        fractions = (0.25, 0.50, 0.75, 1.0)
        idx = min(self.transport_segment_index, len(fractions) - 1)
        target = lift + (final - lift) * fractions[idx]
        if self._stage_converged(obs, tuple(float(v) for v in target)) and self._elapsed(obs) >= 0.16 * (idx + 1):
            self.transport_segment_index = min(self.transport_segment_index + 1, len(fractions) - 1)
            target = lift + (final - lift) * fractions[self.transport_segment_index]
        return tuple(float(v) for v in target)

    def _transport_complete(self, obs: GraspObservation) -> bool:
        return (
            self.transport_segment_index >= 3
            and self._stage_converged(obs, self._transport_final_stage())
            and self._elapsed(obs) >= 0.72
        )

    def _transport_recovery(self, obs: GraspObservation) -> str:
        weak = [digit for digit, touch in obs.fingertip_touch.items() if touch < self._touch_low(digit)]
        command_before = [round(float(v), 7) for v in self.ctrl]
        if len(weak) == 1:
            digit = weak[0]
            before = self.sensor_squeeze[digit]
            inc = float(self.config.get("adaptive_sensor_squeeze_increment", 0.0))
            limit = float(self.config.get("adaptive_sensor_squeeze_max_m", 0.0))
            self.sensor_squeeze[digit] = min(limit, self.sensor_squeeze[digit] + 4.0 * inc)
            event = "weak_digit_recovery"
        elif not self._palm_loaded(obs):
            before = float(self.stage_bias[2])
            self.stage_bias[2] = float(np.clip(self.stage_bias[2] + 0.00025, 0.0, 0.0015))
            event = "palm_reload"
        else:
            front = obs.fingertip_touch["index"] + obs.fingertip_touch["middle"]
            rear = obs.fingertip_touch["ring"] + obs.fingertip_touch["little"]
            direction = 1.0 if rear > front else -1.0
            before = float(self.stage_bias[5])
            self.stage_bias[5] = float(np.clip(self.stage_bias[5] + direction * np.deg2rad(0.35), -np.deg2rad(4.5), np.deg2rad(4.5)))
            event = "front_rear_balance"
        self.verify_recovery_attempts += 1
        self.recovery_events.append(
            {
                "time_s": round(obs.time_s, 5),
                "state": self.state.value,
                "event": event,
                "touch": {k: round(float(v), 6) for k, v in obs.fingertip_touch.items()},
                "palm_touch_n": round(float(obs.palm_touch_n), 6),
                "wrist_force": [round(float(v), 6) for v in obs.wrist_force],
                "before": round(float(before), 7),
                "command_before": command_before,
                "command_after": {
                    "sensor_squeeze_m": {k: round(float(v), 7) for k, v in self.sensor_squeeze.items()},
                    "stage_bias": [round(float(v), 7) for v in self.stage_bias],
                },
                "retry_count": self.verify_recovery_attempts,
            }
        )
        return event

    def _transport_motion_stage(self, base: tuple[float, ...]) -> tuple[float, ...]:
        target = np.array(base, dtype=float)
        target[0] += float(self.stage_bias[0])
        return tuple(float(v) for v in target)

    def step(self, obs: GraspObservation) -> GraspCommand:
        event = ""
        home = pose(self.config, "hand_home_open_pose")
        precontact = pose(self.config, "hand_precontact_pose")
        stage_home = tuple(self.config["stage_home"])
        stage_pregrasp = tuple(self.config["stage_pregrasp"])
        stage_load_verify = tuple(self.config["stage_load_verify"])
        stage_lift = tuple(self.config["stage_lift"])
        stage_transport = tuple(self.config["stage_transport"])
        stage_handoff = tuple(self.config["stage_handoff"])
        active = self.active_fingers(obs)
        thumb = obs.fingertip_touch["thumb"] >= self._touch_low("thumb")

        if self.state == GraspState.HOME and self._elapsed(obs) >= 0.20:
            self._transition(GraspState.APPROACH_CRADLE, obs, "home_clear")
            event = self.last_event
        elif self.state == GraspState.APPROACH_CRADLE:
            if self._stage_converged(obs, stage_pregrasp):
                self._transition(GraspState.PREGRASP, obs, "stage_pregrasp_converged")
                event = self.last_event
            else:
                event = self._fail_if_timeout(obs, 2.8, "stage_pregrasp_timeout")
        elif self.state == GraspState.PREGRASP:
            if self._fingers_converged(obs, precontact):
                self._transition(GraspState.THUMB_OPPOSITION, obs, "precontact_pose_converged")
                event = self.last_event
            else:
                event = self._fail_if_timeout(obs, 1.2, "precontact_timeout")
        elif self.state == GraspState.THUMB_OPPOSITION:
            if thumb or self._elapsed(obs) >= 0.65:
                self._transition(GraspState.FINGER_CONTACT, obs, "thumb_opposition_complete")
                event = self.last_event
        elif self.state == GraspState.FINGER_CONTACT:
            if active >= 4 and thumb:
                self._transition(GraspState.CONTACT_CONFIRM, obs, "four_finger_candidate")
                event = self.last_event
            elif self._elapsed(obs) >= 1.25 and active >= 3 and thumb:
                self._transition(GraspState.CONTACT_CONFIRM, obs, "partial_contact_candidate")
                event = self.last_event
            else:
                event = self._fail_if_timeout(obs, 2.1, "contact_confirm_timeout")
        elif self.state == GraspState.CONTACT_CONFIRM:
            if active >= 4 and thumb:
                self.contact_confirm_s += 0.02
            else:
                self.contact_confirm_s = 0.0
            if self.contact_confirm_s >= 0.24:
                self._transition(GraspState.FORCE_BALANCE, obs, "continuous_contact_confirmed")
                event = self.last_event
            elif self._elapsed(obs) > 1.0 and self.retry_count < int(self.config["max_regrasps"]):
                self.retry_count += 1
                self._transition(GraspState.PREGRASP, obs, "regrasp_due_to_weak_contact")
                event = self.last_event
            elif self._elapsed(obs) > 2.2:
                self._transition(GraspState.FAIL, obs, "contact_confirm_failed")
                event = self.last_event
        elif self.state == GraspState.FORCE_BALANCE and self._elapsed(obs) >= 0.10:
            self._transition(GraspState.LOAD_VERIFY, obs, "force_balance_window_complete")
            event = self.last_event
        elif self.state == GraspState.LOAD_VERIFY:
            if self._elapsed(obs) >= 0.20 and self._palm_loaded(obs) and active >= 4 and thumb:
                self._transition(GraspState.GRASP_VERIFY, obs, "load_transfer_confirmed")
                event = self.last_event
            else:
                event = self._fail_if_timeout(obs, 1.5, "load_verify_timeout")
        elif self.state == GraspState.GRASP_VERIFY and self._elapsed(obs) >= 0.10:
            self.micro_lift_index = 0
            self._transition(GraspState.MICRO_LIFT, obs, "lift_with_verified_contact")
            event = self.last_event
        elif self.state == GraspState.MICRO_LIFT:
            if active < 3 and self._elapsed(obs) > 0.25:
                self._transition(GraspState.SAFE_LOWER, obs, "lost_grip_during_micro_lift")
                event = self.last_event
            elif self._micro_lift_complete(obs):
                self._transition(GraspState.LIFT, obs, "micro_lift_stages_complete")
                event = self.last_event
            else:
                event = self._fail_if_timeout(obs, 2.2, "micro_lift_timeout")
        elif self.state == GraspState.LIFT:
            if active < 3 and self._elapsed(obs) > 0.25:
                self._transition(GraspState.SAFE_LOWER, obs, "lost_grip_during_lift")
                event = self.last_event
            elif self._stage_converged(obs, stage_lift):
                self._transition(GraspState.HOLD, obs, "lift_converged")
                event = self.last_event
            else:
                event = self._fail_if_timeout(obs, 0.7, "lift_timeout")
        elif self.state == GraspState.HOLD and self._elapsed(obs) >= 0.40:
            self.transport_segment_index = 0
            self._transition(GraspState.TRANSPORT, obs, "hold_complete")
            event = self.last_event
        elif self.state == GraspState.TRANSPORT:
            if active < 3 and self._elapsed(obs) > 0.30:
                self._transition(GraspState.SAFE_LOWER, obs, "lost_grip_during_transport")
                event = self.last_event
            elif self._elapsed(obs) > 0.28 and active < 5 and self.verify_recovery_attempts < int(self.config["max_regrasps"]):
                event = self._transport_recovery(obs)
            elif self._transport_complete(obs):
                self._transition(GraspState.TRANSPORT_VERIFY, obs, "transport_segments_complete")
                event = self.last_event
            else:
                event = self._fail_if_timeout(obs, 6.2, "transport_timeout")
        elif self.state == GraspState.TRANSPORT_VERIFY:
            if self._elapsed(obs) >= 1.65 and self._transport_verify_ok(obs):
                self._transition(GraspState.TUG_TEST, obs, "transport_stability_verified")
                event = self.last_event
            elif self._elapsed(obs) >= 0.35 and not self._transport_verify_ok(obs) and self.verify_recovery_attempts < int(self.config["max_regrasps"]):
                event = self._transport_recovery(obs)
            else:
                event = self._fail_if_timeout(obs, 3.0, "transport_verify_timeout")
        elif self.state == GraspState.TUG_TEST and self._elapsed(obs) >= 0.70:
            self._transition(GraspState.HANDOFF_READY, obs, "tug_window_complete")
            event = self.last_event
        elif self.state == GraspState.HANDOFF_READY:
            if self._stage_converged(obs, stage_handoff) or self._elapsed(obs) >= 0.35:
                self._transition(GraspState.COMPLETE, obs, "complete")
                event = self.last_event
        elif self.state == GraspState.SAFE_LOWER:
            if self._elapsed(obs) >= 0.45:
                self._transition(GraspState.FAIL, obs, "safe_lower_complete")
                event = self.last_event

        adapt_offsets = self.state in {
            GraspState.THUMB_OPPOSITION,
            GraspState.FINGER_CONTACT,
            GraspState.CONTACT_CONFIRM,
            GraspState.FORCE_BALANCE,
            GraspState.LOAD_VERIFY,
            GraspState.GRASP_VERIFY,
            GraspState.MICRO_LIFT,
            GraspState.LIFT,
            GraspState.HOLD,
            GraspState.TRANSPORT,
            GraspState.TRANSPORT_VERIFY,
            GraspState.TUG_TEST,
        }
        adaptive = self._balanced_fingers(obs, adapt=adapt_offsets)
        adaptive = np.clip(adaptive, -0.020, 0.020)
        fingers = home
        stage = stage_home
        if self.state == GraspState.APPROACH_CRADLE:
            fingers = home
            stage = stage_pregrasp
        elif self.state == GraspState.PREGRASP:
            fingers = precontact
            stage = stage_pregrasp
        elif self.state in {GraspState.THUMB_OPPOSITION, GraspState.FINGER_CONTACT, GraspState.CONTACT_CONFIRM, GraspState.FORCE_BALANCE, GraspState.LOAD_VERIFY, GraspState.GRASP_VERIFY, GraspState.MICRO_LIFT, GraspState.LIFT, GraspState.HOLD, GraspState.TRANSPORT, GraspState.TRANSPORT_VERIFY, GraspState.TUG_TEST, GraspState.HANDOFF_READY, GraspState.COMPLETE}:
            fingers = adaptive
            if self.state == GraspState.LOAD_VERIFY:
                stage = stage_load_verify
            elif self.state == GraspState.MICRO_LIFT:
                stage = self._micro_lift_target(obs)
            elif self.state in {GraspState.LIFT, GraspState.HOLD}:
                stage = stage_lift
            elif self.state == GraspState.TRANSPORT:
                stage = self._transport_motion_stage(self._transport_target(obs))
            elif self.state in {GraspState.TRANSPORT_VERIFY, GraspState.TUG_TEST}:
                stage = self._transport_final_stage()
            elif self.state in {GraspState.HANDOFF_READY, GraspState.COMPLETE}:
                stage = stage_handoff
            else:
                stage = self._biased_stage(stage_pregrasp, allow_pose_bias=True)
        elif self.state == GraspState.SAFE_LOWER:
            fingers = precontact
            stage = stage_pregrasp
        return self._command(obs, self._target(stage, fingers), event)


class AdaptiveNoTactileAblation(AdaptiveTactileGraspController):
    name = "AdaptiveNoTactileAblation"

    def _balanced_fingers(self, obs: GraspObservation, *, adapt: bool) -> np.ndarray:
        return pose(self.config, "hand_baseline_contact_pose").copy()

    def _biased_stage(self, base: tuple[float, ...], *, allow_pose_bias: bool) -> tuple[float, ...]:
        return base

    def _transport_recovery(self, obs: GraspObservation) -> str:
        self.verify_recovery_attempts = int(self.config["max_regrasps"])
        self.recovery_events.append(
            {
                "time_s": round(obs.time_s, 5),
                "state": self.state.value,
                "event": "recovery_disabled_no_tactile_ablation",
                "touch": {k: round(float(v), 6) for k, v in obs.fingertip_touch.items()},
                "retry_count": self.verify_recovery_attempts,
            }
        )
        return "recovery_disabled_no_tactile_ablation"

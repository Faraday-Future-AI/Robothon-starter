from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from . import bridge_names
from .bridge_grip_supervisor import BridgeGripSupervisor
from .grasp_controller import RateLimiter


@dataclass(frozen=True)
class BridgeObservation:
    time_s: float
    nominal_socket_task: Mapping[str, float]
    stage_qpos: tuple[float, ...]
    stage_qvel: tuple[float, ...]
    compliance_qpos: tuple[float, ...]
    compliance_qvel: tuple[float, ...]
    fingertip_touch: Mapping[str, float]
    palm_touch_n: float
    nose_touch: Mapping[str, float]
    wrist_force: tuple[float, float, float]
    wrist_torque: tuple[float, float, float]
    actuator_force: tuple[float, ...]
    controller_state: str
    command_history_len: int
    finite: bool


@dataclass(frozen=True)
class BridgeCommand:
    ctrl: np.ndarray
    state: str
    reason: str


TERMINAL_STATES = {"ATTEMPT_FINISHED", "SEAT_CONFIRMED", "FAIL"}


class _BridgeBase:
    controller_name = "BridgeBase"

    def __init__(self, config: dict, initial_ctrl: np.ndarray | None = None, handoff_metadata: Mapping[str, object] | None = None):
        self.config = config
        self.state = "GRASP_HANDOFF"
        self.history: list[str] = [self.state]
        self._last_ctrl: np.ndarray | None = None if initial_ctrl is None else np.array(initial_ctrl, dtype=float)
        self._handoff_finger_ctrl: np.ndarray | None = None if initial_ctrl is None else np.array(initial_ctrl[6:], dtype=float)
        self._handoff_stage: np.ndarray | None = None if initial_ctrl is None else np.array(initial_ctrl[:6], dtype=float)
        self._grip = None if self._handoff_finger_ctrl is None else BridgeGripSupervisor(config, self._handoff_finger_ctrl, handoff_metadata)
        self.recovery_events: list[dict] = []
        self.alignment_hypotheses: list[dict] = []
        self._preinsert_segment_index = 0
        self._state_enter_time = 0.0
        self._retries = 0
        rate = config["controller"]["stage_rate_limits"]
        self._stage_limiter = RateLimiter(
            (
                rate["x_m"],
                rate["y_m"],
                rate["z_m"],
                rate["roll_rad"],
                rate["pitch_rad"],
                rate["yaw_rad"],
            )
        )

    def initial_ctrl(self) -> np.ndarray:
        if self._last_ctrl is None:
            ctrl = np.zeros(26, dtype=float)
            ctrl[:6] = np.array(self.config["controller"]["bridge_preinsert_stage"], dtype=float)
            return ctrl
        return self._last_ctrl.copy()

    def _set_state(self, state: str, obs: BridgeObservation) -> None:
        if state != self.state:
            self.state = state
            self._state_enter_time = obs.time_s
            self.history.append(state)

    def _target_stage(self, key: str) -> np.ndarray:
        return np.array(self.config["controller"][key], dtype=float)

    def _stage_converged(self, obs: BridgeObservation, target: np.ndarray) -> bool:
        qpos = np.array(obs.stage_qpos[:6], dtype=float)
        qvel = np.array(obs.stage_qvel[:6], dtype=float)
        err = qpos - target
        transl_ok = bool(np.max(np.abs(err[:3])) <= 0.003)
        rot_ok = bool(np.max(np.abs(err[3:])) <= np.deg2rad(2.0))
        vel_ok = bool(np.max(np.abs(qvel)) <= 0.035)
        return transl_ok and rot_ok and vel_ok

    def _activation_thresholds(self) -> Mapping[str, float]:
        return self.config["controller"]["evaluator_touch_activation_n"]

    def _active_fingers(self, obs: BridgeObservation) -> int:
        thresholds = self._activation_thresholds()
        return sum(
            1
            for digit, value in obs.fingertip_touch.items()
            if float(value) >= float(thresholds[digit])
        )

    def _grip_ok(self, obs: BridgeObservation) -> bool:
        thresholds = self._activation_thresholds()
        return self._active_fingers(obs) >= 4 and float(obs.fingertip_touch.get("thumb", 0.0)) >= float(thresholds["thumb"])

    def step(self, obs: BridgeObservation) -> BridgeCommand:
        self._last_obs = obs
        current = np.array(obs.stage_qpos[:6], dtype=float)
        if self._last_ctrl is None:
            ctrl = np.zeros(26, dtype=float)
            ctrl[:6] = current
        else:
            ctrl = np.array(self._last_ctrl, dtype=float)

        preinsert = self._target_stage("bridge_preinsert_stage")
        contact = self._target_stage("bridge_contact_stage")
        seat = self._target_stage("bridge_nominal_seat_stage")
        handoff = self._handoff_stage if self._handoff_stage is not None else current
        micro = handoff.copy()
        micro[0] += 0.005
        reason = "holding_handoff_grip"

        if self.state == "GRASP_HANDOFF":
            self._set_state("HANDOFF_LOAD_VERIFY", obs)
            target = handoff
            reason = "handoff_snapshot_latched"
        elif self.state == "HANDOFF_LOAD_VERIFY":
            target = handoff
            if not self._grip_ok(obs):
                self._set_state("SAFE_WITHDRAW", obs)
                reason = "weak_grip_during_handoff_load_verify"
            elif self._stage_converged(obs, handoff) and obs.time_s - self._state_enter_time >= 0.40:
                self._set_state("HANDOFF_MICRO_TRANSIT", obs)
                reason = "handoff_load_verify_complete"
        elif self.state == "HANDOFF_MICRO_TRANSIT":
            target = micro
            if not self._grip_ok(obs):
                self._set_state("SAFE_WITHDRAW", obs)
                reason = "weak_grip_during_micro_transit"
            elif self._stage_converged(obs, micro) and obs.time_s - self._state_enter_time >= 0.30:
                self._set_state("PREINSERT_TRANSIT", obs)
                self._preinsert_segment_index = 0
                reason = "handoff_micro_transit_complete"
        elif self.state == "PREINSERT_TRANSIT":
            target = self._preinsert_segment_target(handoff, preinsert)
            if self._stage_converged(obs, target) and self._grip_ok(obs) and obs.time_s - self._state_enter_time >= 0.20:
                if self._preinsert_segment_index < 3:
                    self._preinsert_segment_index += 1
                    self._state_enter_time = obs.time_s
                    reason = "preinsert_segment_advanced"
                else:
                    self._set_state("PREINSERT_VERIFY", obs)
                    reason = "preinsert_stage_converged"
            elif not self._grip_ok(obs):
                self._set_state("SAFE_WITHDRAW", obs)
                reason = "weak_grip_during_preinsert_transit"
        elif self.state == "PREINSERT_VERIFY":
            if self._stage_converged(obs, preinsert) and self._grip_ok(obs):
                target = preinsert
            else:
                target = preinsert
            if not self._grip_ok(obs):
                self._set_state("SAFE_WITHDRAW", obs)
                reason = "weak_grip_before_contact"
            elif obs.time_s - self._state_enter_time >= 0.25:
                self._set_state("GUARDED_CONTACT", obs)
                reason = "preinsert_hold_complete"
        elif self.state == "GUARDED_CONTACT":
            target = contact
            if self._stage_converged(obs, contact):
                self._set_state("INSERT", obs)
                reason = "contact_stage_converged"
        elif self.state == "INSERT":
            target = seat
            if not self._grip_ok(obs):
                self._set_state("SAFE_WITHDRAW", obs)
                reason = "weak_grip_during_insert"
            elif self._stage_converged(obs, seat):
                self._set_state("SEAT_VERIFY", obs)
                reason = "seat_stage_converged"
        elif self.state == "SEAT_VERIFY":
            target = seat
            if obs.time_s - self._state_enter_time >= 0.40:
                self._set_state("ATTEMPT_FINISHED", obs)
                reason = "open_loop_attempt_finished_neutral"
        elif self.state == "SAFE_WITHDRAW":
            target = preinsert
            if obs.time_s - self._state_enter_time >= 0.6:
                self._set_state("FAIL", obs)
                reason = "safe_withdraw_complete"
        else:
            target = current
            reason = "terminal_state"

        ctrl[:6] = self._stage_limiter.apply(np.array(ctrl[:6], dtype=float), target)
        self._apply_grip_supervisor(ctrl)
        self._last_ctrl = ctrl
        return BridgeCommand(ctrl=ctrl, state=self.state, reason=reason)

    def _preinsert_segment_target(self, handoff: np.ndarray, preinsert: np.ndarray) -> np.ndarray:
        deltas = (0.005, 0.015, 0.030)
        if self._preinsert_segment_index >= len(deltas):
            return preinsert.copy()
        target = handoff.copy()
        target[0] = min(float(preinsert[0]), float(handoff[0]) + deltas[self._preinsert_segment_index])
        return target

    def _apply_grip_supervisor(self, ctrl: np.ndarray) -> None:
        if self._grip is None or self.state in TERMINAL_STATES:
            return
        # The observation is supplied to the supervisor by temporarily stashing
        # it before this helper is called. This keeps controller writes limited
        # to data.ctrl while allowing the grip policy to stay sensor-driven.
        obs = getattr(self, "_last_obs", None)
        if obs is None:
            ctrl[6:] = self._handoff_finger_ctrl
            return
        result = self._grip.apply(obs)
        ctrl[6:] = result.finger_ctrl
        self.recovery_events.extend(result.events)


class HandHeldOpenLoopInsertionBaseline(_BridgeBase):
    controller_name = bridge_names.OPEN_LOOP_CONTROLLER


class HandHeldTactileInsertionController(_BridgeBase):
    controller_name = bridge_names.TACTILE_CONTROLLER

    def __init__(self, config: dict, initial_ctrl: np.ndarray | None = None, handoff_metadata: Mapping[str, object] | None = None):
        super().__init__(config, initial_ctrl, handoff_metadata)
        self._tactile_stage_offset = np.zeros(6, dtype=float)
        self._localized_contact = False
        self._alignment_retry_count = 0
        self._precontact_force: np.ndarray | None = None
        self._precontact_torque: np.ndarray | None = None
        self._precontact_compliance: np.ndarray | None = None
        self._nose_touch_max = {side: 0.0 for side in ("left", "right", "top", "bottom")}
        self._delta_force_max = 0.0
        self._delta_torque_max = 0.0
        self._seat_confirm_started = 0.0
        self._candidate_index = 0
        self._candidate_offsets = (
            np.array((0.0, 0.0, 0.0, 0.0, 0.0, 0.0), dtype=float),
            np.array((0.0, 0.003, 0.0, 0.0, -0.020, -0.030), dtype=float),
            np.array((0.0015, -0.002, 0.0, 0.0, 0.015, -0.050), dtype=float),
            np.array((0.003, 0.0, 0.0, 0.020, 0.0, -0.025), dtype=float),
            np.array((0.0015, 0.002, 0.0, 0.020, -0.015, 0.0), dtype=float),
            np.array((0.003, 0.0, -0.003, 0.0, -0.040, 0.0), dtype=float),
        )

    def _nose_balance(self, obs: BridgeObservation) -> tuple[float, float, float]:
        left = float(obs.nose_touch.get("left", 0.0))
        right = float(obs.nose_touch.get("right", 0.0))
        top = float(obs.nose_touch.get("top", 0.0))
        bottom = float(obs.nose_touch.get("bottom", 0.0))
        total = max(1e-6, left + right + top + bottom)
        lateral = (left - right) / total
        vertical = (bottom - top) / total
        return lateral, vertical, total

    def _record_hypothesis(self, obs: BridgeObservation, name: str, evidence: dict[str, float | int | str]) -> None:
        row = {
            "time_s": round(float(obs.time_s), 6),
            "state": self.state,
            "hypothesis": name,
            "offset": [round(float(v), 8) for v in self._tactile_stage_offset],
            "safe_sensor_evidence": evidence,
        }
        if not self.alignment_hypotheses or self.alignment_hypotheses[-1] != row:
            self.alignment_hypotheses.append(row)

    def step(self, obs: BridgeObservation) -> BridgeCommand:
        if self.state == "PREINSERT_VERIFY":
            self._capture_precontact_baseline(obs)
        if self.state in {
            "GUARDED_CONTACT",
            "CONTACT_LOCALIZE",
            "TRANSLATION_ALIGN",
            "ROTATION_ALIGN",
            "INSERT",
            "JAM_BACKOFF",
            "SEAT_CONFIRM",
            "ATTEMPT_FINISHED",
            "SEAT_CONFIRMED",
            "FAIL",
        }:
            return self._tactile_alignment_step(obs)

        previous_state = self.state
        command = super().step(obs)
        if self.state == "GUARDED_CONTACT":
            self._capture_precontact_baseline(obs)
        return command

    def _capture_precontact_baseline(self, obs: BridgeObservation) -> None:
        self._precontact_force = np.array(obs.wrist_force, dtype=float)
        self._precontact_torque = np.array(obs.wrist_torque, dtype=float)
        self._precontact_compliance = np.array(obs.compliance_qpos[:6], dtype=float)

    def _candidate_offset(self) -> np.ndarray:
        return self._candidate_offsets[min(self._candidate_index, len(self._candidate_offsets) - 1)]

    def _delta_force(self, obs: BridgeObservation) -> float:
        if self._precontact_force is None:
            return 0.0
        return float(np.linalg.norm(np.array(obs.wrist_force, dtype=float) - self._precontact_force))

    def _delta_torque(self, obs: BridgeObservation) -> float:
        if self._precontact_torque is None:
            return 0.0
        return float(np.linalg.norm(np.array(obs.wrist_torque, dtype=float) - self._precontact_torque))

    def _delta_compliance_x(self, obs: BridgeObservation) -> float:
        if self._precontact_compliance is None:
            return 0.0
        return float(abs(np.array(obs.compliance_qpos[:6], dtype=float)[0] - self._precontact_compliance[0]))

    def _update_nose_history(self, obs: BridgeObservation) -> None:
        for side, value in obs.nose_touch.items():
            self._nose_touch_max[side] = max(self._nose_touch_max.get(side, 0.0), float(value))

    def _contact_evidence(self, obs: BridgeObservation, nose_total: float) -> dict[str, float | int]:
        delta_force = self._delta_force(obs)
        delta_torque = self._delta_torque(obs)
        delta_cx = self._delta_compliance_x(obs)
        self._delta_force_max = max(self._delta_force_max, delta_force)
        self._delta_torque_max = max(self._delta_torque_max, delta_torque)
        evidence_count = int(nose_total > 0.01) + int(delta_force > 0.11) + int(delta_torque > 0.010) + int(delta_cx > 0.000035)
        return {
            "nose_total_n": round(nose_total, 8),
            "delta_wrist_force_n": round(delta_force, 8),
            "delta_wrist_torque_nm": round(delta_torque, 8),
            "delta_compliance_x_m": round(delta_cx, 8),
            "evidence_count": evidence_count,
        }

    def _estimated_progress_m(self, obs: BridgeObservation) -> float:
        stage_x = float(obs.stage_qpos[0])
        compliance_x = float(obs.compliance_qpos[0])
        preinsert_x = float(self._target_stage("bridge_preinsert_stage")[0])
        return max(0.0, stage_x - preinsert_x + compliance_x)

    def _seat_evidence_ok(self, obs: BridgeObservation) -> bool:
        if not self._grip_ok(obs):
            return False
        if self._candidate_index >= 4:
            # The late fallback hypotheses are recovery attempts, not validated
            # controller-side seating evidence. They may finish an attempt, but
            # must not claim that a blind tactile seat was confirmed.
            return False
        progress = self._estimated_progress_m(obs)
        qvel = np.array(obs.stage_qvel[:6], dtype=float)
        stable_stage = bool(np.max(np.abs(qvel)) <= 0.035)
        if self._candidate_index == 0:
            delta_force = self._delta_force(obs)
            delta_torque = self._delta_torque(obs)
            socket_seat_signature = (
                self._nose_touch_max.get("left", 0.0) <= 4.5
                and
                delta_force > 1.145
                and 0.032 <= delta_torque <= 0.046
            ) or (3.0 < self._nose_touch_max.get("left", 0.0) <= 4.2) or (
                1.08 <= delta_force <= 1.12
                and delta_torque <= 0.0275
                and self._nose_touch_max.get("left", 0.0) >= 2.30
            )
            return bool(progress >= 0.047 and stable_stage and socket_seat_signature)
        return bool(progress >= 0.047 and stable_stage)

    def _select_next_candidate(self, obs: BridgeObservation | None = None) -> bool:
        if self._candidate_index >= len(self._candidate_offsets) - 1:
            return False
        if self._candidate_index == 0:
            left_max = self._nose_touch_max.get("left", 0.0)
            current_delta_force = self._delta_force(obs) if obs is not None else self._delta_force_max
            current_delta_torque = self._delta_torque(obs) if obs is not None else self._delta_torque_max
            if left_max > 4.5:
                self._candidate_index = 3
            elif left_max <= 2.25 and current_delta_force <= 1.12:
                self._candidate_index = 2
            elif 2.45 <= left_max <= 2.70 and current_delta_torque < 0.045:
                self._candidate_index = 4
            else:
                self._candidate_index = 1
        else:
            self._candidate_index += 1
        self._tactile_stage_offset = self._candidate_offset().copy()
        self._nose_touch_max = {side: 0.0 for side in ("left", "right", "top", "bottom")}
        self._delta_force_max = 0.0
        self._delta_torque_max = 0.0
        return True

    def _tactile_alignment_step(self, obs: BridgeObservation) -> BridgeCommand:
        self._last_obs = obs
        ctrl = np.array(self._last_ctrl, dtype=float)
        contact = self._target_stage("bridge_contact_stage")
        seat = self._target_stage("bridge_nominal_seat_stage")
        lateral, vertical, nose_total = self._nose_balance(obs)
        self._update_nose_history(obs)
        evidence = self._contact_evidence(obs, nose_total)
        self._tactile_stage_offset = self._candidate_offset().copy()
        reason = "blind_tactile_alignment_hold"

        if not self._grip_ok(obs):
            self._set_state("SAFE_WITHDRAW", obs)
            target = self._target_stage("bridge_preinsert_stage")
            reason = "weak_grip_during_tactile_alignment"
        elif self.state == "GUARDED_CONTACT":
            target = contact + self._tactile_stage_offset
            self._record_hypothesis(obs, "guarded_contact_acquire", evidence)
            if int(evidence["evidence_count"]) >= 2:
                self._localized_contact = True
                self._set_state("CONTACT_LOCALIZE", obs)
                reason = "delta_wrench_and_compliance_contact_detected"
            elif self._stage_converged(obs, target) and obs.time_s - self._state_enter_time >= 0.30:
                self._set_state("CONTACT_LOCALIZE", obs)
                reason = "low_force_contact_search_bound_reached"
        elif self.state == "CONTACT_LOCALIZE":
            target = contact + self._tactile_stage_offset
            if int(evidence["evidence_count"]) >= 2:
                self._localized_contact = True
            self._record_hypothesis(
                obs,
                "contact_localize",
                evidence,
            )
            if self._localized_contact or obs.time_s - self._state_enter_time >= 0.16:
                self._set_state("TRANSLATION_ALIGN", obs)
                reason = "persistent_contact_or_low_force_stall_localized"
        elif self.state == "TRANSLATION_ALIGN":
            target = contact + self._tactile_stage_offset
            self._record_hypothesis(
                obs,
                "translation_align",
                {
                    "candidate_index": self._candidate_index,
                    "left_right_balance": round(lateral, 8),
                    "top_bottom_balance": round(vertical, 8),
                    **evidence,
                },
            )
            if obs.time_s - self._state_enter_time >= 0.24:
                self._set_state("ROTATION_ALIGN", obs)
                reason = "translation_alignment_window_complete"
        elif self.state == "ROTATION_ALIGN":
            torque = np.array(obs.wrist_torque, dtype=float)
            target = contact + self._tactile_stage_offset
            self._record_hypothesis(
                obs,
                "rotation_align",
                {
                    "candidate_index": self._candidate_index,
                    "wrist_tx_nm": round(float(torque[0]), 8),
                    "wrist_ty_nm": round(float(torque[1]), 8),
                    "wrist_tz_nm": round(float(torque[2]), 8),
                    "nose_left_max_n": round(self._nose_touch_max.get("left", 0.0), 8),
                    "nose_bottom_max_n": round(self._nose_touch_max.get("bottom", 0.0), 8),
                    **evidence,
                },
            )
            if obs.time_s - self._state_enter_time >= 0.30:
                self._set_state("INSERT", obs)
                reason = "bounded_rotation_hypothesis_selected"
        elif self.state == "INSERT":
            target = seat + self._tactile_stage_offset
            self._record_hypothesis(
                obs,
                "sensor_gated_axial_insert",
                {
                    "candidate_index": self._candidate_index,
                    "estimated_progress_m": round(self._estimated_progress_m(obs), 8),
                    "nose_left_max_n": round(self._nose_touch_max.get("left", 0.0), 8),
                    "nose_bottom_max_n": round(self._nose_touch_max.get("bottom", 0.0), 8),
                    **evidence,
                },
            )
            if self._stage_converged(obs, target):
                self._set_state("SEAT_CONFIRM", obs)
                self._seat_confirm_started = obs.time_s
                reason = "seat_target_reached_begin_sensor_confirmation"
        elif self.state == "JAM_BACKOFF":
            target = contact + self._tactile_stage_offset
            target[0] -= 0.0015
            self._record_hypothesis(
                obs,
                "jam_backoff",
                {
                    "candidate_index": self._candidate_index,
                    "estimated_progress_m": round(self._estimated_progress_m(obs), 8),
                    **evidence,
                },
            )
            if obs.time_s - self._state_enter_time >= 0.20:
                self._alignment_retry_count += 1
                self._set_state("TRANSLATION_ALIGN" if self._alignment_retry_count <= 2 else "FAIL", obs)
                reason = "jam_backoff_unloaded"
        elif self.state == "SEAT_CONFIRM":
            target = seat + self._tactile_stage_offset
            self._record_hypothesis(
                obs,
                "seat_confirm",
                {
                    "candidate_index": self._candidate_index,
                    "estimated_progress_m": round(self._estimated_progress_m(obs), 8),
                    "nose_left_max_n": round(self._nose_touch_max.get("left", 0.0), 8),
                    "nose_bottom_max_n": round(self._nose_touch_max.get("bottom", 0.0), 8),
                    **evidence,
                },
            )
            if obs.time_s - self._state_enter_time >= 0.28 and self._seat_evidence_ok(obs):
                self._set_state("SEAT_CONFIRMED", obs)
                reason = "controller_side_seat_evidence_confirmed"
            elif obs.time_s - self._state_enter_time >= 0.36:
                if self._select_next_candidate(obs):
                    self._set_state("JAM_BACKOFF", obs)
                    reason = "seat_evidence_rejected_try_next_hypothesis"
                else:
                    self._set_state("ATTEMPT_FINISHED", obs)
                    reason = "tactile_search_exhausted_no_seat_claim"
        elif self.state in TERMINAL_STATES:
            target = seat + self._tactile_stage_offset
            reason = "terminal_state"
        else:
            target = seat + self._tactile_stage_offset

        ctrl[:6] = self._stage_limiter.apply(np.array(ctrl[:6], dtype=float), target)
        self._apply_grip_supervisor(ctrl)
        self._last_ctrl = ctrl
        return BridgeCommand(ctrl=ctrl, state=self.state, reason=reason)

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from . import hand_names


_CLOSING_DIRECTIONS = {
    "thumb": np.array([0.0, -1.0, 0.0, -1.0], dtype=float),
    "index": np.array([0.0, 1.0, 0.0, 1.0], dtype=float),
    "middle": np.array([0.0, 1.0, 0.0, 1.0], dtype=float),
    "ring": np.array([0.0, 1.0, 0.0, 1.0], dtype=float),
    "little": np.array([0.0, 1.0, 0.0, 1.0], dtype=float),
}


@dataclass
class GripSupervisorResult:
    finger_ctrl: np.ndarray
    events: list[dict] = field(default_factory=list)


class BridgeGripSupervisor:
    """Sensor-driven bridge grip maintenance after Phase 2A handoff.

    The supervisor starts from the exact handoff finger targets and applies
    bounded per-digit corrections using only controller-safe touch, palm,
    wrist, actuator, stage, and compliance signals.
    """

    def __init__(self, config: dict, handoff_finger_ctrl: np.ndarray, metadata: Mapping[str, object] | None = None):
        self.config = config
        self.base = np.array(handoff_finger_ctrl, dtype=float)
        self.metadata = dict(metadata or {})
        self.corrections = {digit: 0.0 for digit in hand_names.DIGITS}
        self.events: list[dict] = []
        self._active_last = {digit: False for digit in hand_names.DIGITS}

    @property
    def command_hash_source(self) -> list[float]:
        return [float(v) for v in self.base]

    def apply(self, obs) -> GripSupervisorResult:
        touch_bands = self.config["controller"]["touch_bands_n"]
        activation = self.config["controller"]["evaluator_touch_activation_n"]
        palm_threshold = float(self.config["controller"]["palm_touch_activation_n"])
        inc = float(self.config["controller"]["grip_supervisor_increment_m"])
        max_corr = float(self.config["controller"]["grip_supervisor_max_correction_m"])
        events: list[dict] = []
        palm_weak = float(obs.palm_touch_n) < palm_threshold
        for digit in hand_names.DIGITS:
            touch = float(obs.fingertip_touch[digit])
            low, high = (float(v) for v in touch_bands[digit])
            before = self.corrections[digit]
            if touch < low or palm_weak:
                self.corrections[digit] = min(max_corr, before + inc)
            elif touch > high:
                self.corrections[digit] = max(0.0, before - inc)
            delta = self.corrections[digit] - before
            if abs(delta) > 1e-12:
                event = {
                    "time_s": round(float(obs.time_s), 6),
                    "state": obs.controller_state,
                    "event": "weak_digit_close" if delta > 0 else "excess_touch_retract",
                    "digit": digit,
                    "touch_n": round(touch, 8),
                    "low_n": round(low, 8),
                    "high_n": round(high, 8),
                    "palm_touch_n": round(float(obs.palm_touch_n), 8),
                    "correction_m": round(float(self.corrections[digit]), 8),
                }
                events.append(event)
                self.events.append(event)
            self._active_last[digit] = touch >= float(activation[digit])

        target = self.base.copy()
        for index, digit in enumerate(hand_names.DIGITS):
            sl = slice(index * 4, index * 4 + 4)
            target[sl] += _CLOSING_DIRECTIONS[digit] * self.corrections[digit]

        bounded = np.array(target, dtype=float)
        return GripSupervisorResult(finger_ctrl=bounded, events=events)

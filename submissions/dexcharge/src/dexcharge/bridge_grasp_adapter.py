from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from . import hand_names
from .grasp_controller import AdaptiveTactileGraspController, GraspState
from .grasp_episode import (
    active_digits_from_touch,
    evaluator_touch_thresholds,
    load_hand_config,
    make_observation,
)
from .hand_sensors import (
    contact_audit,
    fingertip_touches,
    frame_pos,
    palm_touch,
    stage_velocities,
)


@dataclass(frozen=True)
class HandoffSnapshot:
    time_s: float
    ctrl: list[float]
    active_digits: list[str]
    palm_touch_n: float
    connector_lift_m: float
    cradle_clear_s: float
    command_hash_source: list[float]
    state: str
    digit_offsets: dict[str, float]
    station_offsets: dict[str, float]
    sensor_squeeze: dict[str, float]
    touch_history_s: dict[str, float]


class Phase2AGraspHandoffAdapter:
    """Adapter around the frozen Phase 2A adaptive grasp controller.

    The bridge uses this wrapper only to run the existing grasp controller to
    HOLD and to preserve the resulting actuator targets. It does not expose
    connector pose or evaluator labels to the grasp controller.
    """

    def __init__(self) -> None:
        self.hand_config = load_hand_config()
        self.controller_config = json.loads(json.dumps(self.hand_config["controller"]))
        self.controller = AdaptiveTactileGraspController(self.controller_config)
        self.thresholds = evaluator_touch_thresholds(self.hand_config)
        self.persistence = {digit: 0.0 for digit in hand_names.DIGITS}
        self.initial_connector_z: float | None = None
        self.cradle_clear_s = 0.0
        self.snapshot: HandoffSnapshot | None = None
        self._hold_start_s: float | None = None

    @property
    def initial_ctrl(self) -> np.ndarray:
        return self.controller.ctrl.copy()

    def step(self, model: mujoco.MjModel, data: mujoco.MjData, control_dt_s: float) -> np.ndarray:
        if self.initial_connector_z is None:
            self.initial_connector_z = float(frame_pos(model, data, "connector_frame")[2])
        touches = fingertip_touches(model, data)
        for digit, value in touches.items():
            self.persistence[digit] = self.persistence[digit] + control_dt_s if value >= self.thresholds[digit] else 0.0
        obs = make_observation(
            model,
            data,
            self.hand_config,
            self.controller.state.value,
            self.persistence,
            len(self.controller.history),
        )
        command = self.controller.step(obs)
        if self.controller.state == GraspState.HOLD:
            if self._hold_start_s is None:
                self._hold_start_s = float(data.time)
        else:
            self._hold_start_s = None
        audit = contact_audit(model, data)
        self.cradle_clear_s = self.cradle_clear_s + control_dt_s if not audit.connector_cradle_contact else 0.0
        if self._handoff_ready(model, data):
            self.snapshot = self._snapshot(model, data)
        return command.ctrl.copy()

    def _handoff_ready(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        if self.controller.state != GraspState.HOLD:
            return False
        touches = fingertip_touches(model, data)
        active = active_digits_from_touch(touches, self.thresholds)
        connector_z = float(frame_pos(model, data, "connector_frame")[2])
        lift = connector_z - float(self.initial_connector_z or connector_z)
        hold_s = float(data.time) - float(self._hold_start_s or data.time)
        active_persistence = min(self.persistence[digit] for digit in active) if active else 0.0
        return (
            "thumb" in active
            and len(active) >= 4
            and hold_s >= 0.30
            and active_persistence >= 0.20
            and palm_touch(model, data) >= float(self.controller_config.get("evaluator_palm_touch_activation_n", 0.05))
            and max(abs(v) for v in stage_velocities(model, data)) <= float(self.controller_config["stage_velocity_tolerance"])
            and lift >= 0.050
            and self.cradle_clear_s >= 0.25
        )

    def _snapshot(self, model: mujoco.MjModel, data: mujoco.MjData) -> HandoffSnapshot:
        touches = fingertip_touches(model, data)
        active = active_digits_from_touch(touches, self.thresholds)
        connector_z = float(frame_pos(model, data, "connector_frame")[2])
        lift = connector_z - float(self.initial_connector_z or connector_z)
        ctrl = [float(v) for v in data.ctrl]
        return HandoffSnapshot(
            time_s=float(data.time),
            ctrl=ctrl,
            active_digits=active,
            palm_touch_n=float(palm_touch(model, data)),
            connector_lift_m=float(lift),
            cradle_clear_s=float(self.cradle_clear_s),
            command_hash_source=ctrl[6:],
            state=self.controller.state.value,
            digit_offsets={k: float(v) for k, v in getattr(self.controller, "digit_offsets", {}).items()},
            station_offsets={k: float(v) for k, v in getattr(self.controller, "station_offsets", {}).items()},
            sensor_squeeze={k: float(v) for k, v in getattr(self.controller, "sensor_squeeze", {}).items()},
            touch_history_s={k: float(v) for k, v in self.persistence.items()},
        )

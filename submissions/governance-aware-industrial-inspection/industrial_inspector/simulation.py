"""MuJoCo runtime and low-level rover interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = PROJECT_ROOT / "models" / "scene.xml"


@dataclass(frozen=True)
class RoverState:
    """Minimal state exposed to planning and control."""

    time: float
    position: np.ndarray
    yaw: float
    linear_velocity: float
    angular_velocity: float
    ranges: np.ndarray
    bumper_force: float


class Simulation:
    """Owns MuJoCo state and applies actuator controls through ``mj_step``."""

    WHEEL_RADIUS = 0.09
    TRACK_WIDTH = 0.42
    DRIVE_COMPENSATION = 4.0

    def __init__(self, model_path: Path = DEFAULT_MODEL) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self._actuator_ids = {
            name: self.model.actuator(name).id
            for name in ("left_wheel_velocity", "right_wheel_velocity", "mast_pan_position", "mast_tilt_position")
        }
        self._sensor_slices = {
            name: slice(
                self.model.sensor(name).adr[0],
                self.model.sensor(name).adr[0] + self.model.sensor(name).dim[0],
            )
            for name in (
                "front_range",
                "front_left_range",
                "front_right_range",
                "left_range",
                "right_range",
                "bumper_contact",
            )
        }
        mujoco.mj_forward(self.model, self.data)

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def set_drive_velocity(self, linear: float, angular: float) -> None:
        half_track = self.TRACK_WIDTH / 2.0
        # The wheel joint axes point along +Y, so forward chassis motion uses
        # negative joint velocity in this model.
        left = -self.DRIVE_COMPENSATION * (linear - angular * half_track) / self.WHEEL_RADIUS
        right = -self.DRIVE_COMPENSATION * (linear + angular * half_track) / self.WHEEL_RADIUS
        self.data.ctrl[self._actuator_ids["left_wheel_velocity"]] = np.clip(left, -24.0, 24.0)
        self.data.ctrl[self._actuator_ids["right_wheel_velocity"]] = np.clip(right, -24.0, 24.0)

    def set_mast(self, pan: float, tilt: float) -> None:
        self.data.ctrl[self._actuator_ids["mast_pan_position"]] = np.clip(pan, -1.57, 1.57)
        self.data.ctrl[self._actuator_ids["mast_tilt_position"]] = np.clip(tilt, -0.65, 0.45)

    def step(self, steps: int = 1) -> None:
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)

    def move_worker(self) -> None:
        """Move the worker proxy on a deterministic crossing trajectory."""
        worker_id = self.model.body("worker_proxy").mocapid[0]
        if worker_id >= 0:
            self.data.mocap_pos[worker_id] = [
                -0.1 + 0.55 * np.sin(0.16 * self.data.time),
                -2.2 + 0.55 * np.sin(0.31 * self.data.time),
                0.42,
            ]

    def body_position(self, name: str) -> np.ndarray:
        return self.data.body(name).xpos.copy()

    @property
    def actuator_effort(self) -> float:
        return float(np.sum(np.abs(self.data.actuator_force * self.data.actuator_velocity)))

    def sensor(self, name: str) -> np.ndarray:
        values = self.data.sensordata[self._sensor_slices[name]].copy()
        if "range" in name:
            values[values < 0.0] = 10.0
        return values

    def state(self) -> RoverState:
        chassis = self.data.body("chassis")
        quat = chassis.xquat
        yaw = float(np.arctan2(2.0 * (quat[0] * quat[3] + quat[1] * quat[2]), 1.0 - 2.0 * (quat[2] ** 2 + quat[3] ** 2)))
        ranges = np.array(
            [
                self.sensor("front_range")[0],
                self.sensor("front_left_range")[0],
                self.sensor("front_right_range")[0],
                self.sensor("left_range")[0],
                self.sensor("right_range")[0],
            ]
        )
        return RoverState(
            time=float(self.data.time),
            position=chassis.xpos.copy(),
            yaw=yaw,
            linear_velocity=float(np.linalg.norm(chassis.cvel[3:5])),
            angular_velocity=float(chassis.cvel[2]),
            ranges=ranges,
            bumper_force=float(self.sensor("bumper_contact")[0]),
        )

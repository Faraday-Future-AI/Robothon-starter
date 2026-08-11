"""Servo loops that sit between the policy and MuJoCo actuators.

Two small controllers are provided:

* ArmController      - rate-limited joint-space position servo.
* GripperController  - open/close motion with tactile stall detection.

Both write into data.ctrl only; all physics integration is left to the caller
so that the same controllers can be driven from a scripted policy, a keyboard
teleoperation loop, or a learned policy.
"""

from __future__ import annotations

from typing import Sequence

import mujoco
import numpy as np


class ArmController:
    """Rate-limited joint position servo for the arm chain.

    MuJoCo position actuators are stiff; commanding a large step in a single
    control tick produces an unrealistic jerk and can fling grasped objects
    out of the gripper. This controller therefore slews the commanded set
    point towards the desired pose at a bounded joint velocity.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        joint_names: Sequence[str],
        actuator_names: Sequence[str],
        max_joint_vel: float = 1.6,
    ) -> None:
        if len(joint_names) != len(actuator_names):
            raise ValueError("joint_names and actuator_names must be the same length")

        self.model = model
        self.data = data
        self.joint_names = list(joint_names)
        self.actuator_names = list(actuator_names)

        self.qpos_ids = np.array([model.joint(n).qposadr[0] for n in self.joint_names])
        self.qvel_ids = np.array([model.joint(n).dofadr[0] for n in self.joint_names])
        self.act_ids = np.array(
            [model.actuator(n).id for n in self.actuator_names], dtype=int
        )
        self.ctrl_range = np.array(
            [model.actuator(n).ctrlrange for n in self.actuator_names]
        )

        self.max_joint_vel = float(max_joint_vel)
        self.setpoint = self.measured_qpos()

    # ------------------------------------------------------------------ state
    def measured_qpos(self) -> np.ndarray:
        return self.data.qpos[self.qpos_ids].copy()

    def measured_qvel(self) -> np.ndarray:
        return self.data.qvel[self.qvel_ids].copy()

    def reset(self, qpos: Sequence[float]) -> None:
        """Hard-reset the servo (used right after an environment reset)."""
        qpos = np.asarray(qpos, dtype=float)
        self.data.qpos[self.qpos_ids] = qpos
        self.data.qvel[self.qvel_ids] = 0.0
        self.setpoint = qpos.copy()
        self.data.ctrl[self.act_ids] = self._clamp(qpos)

    # ----------------------------------------------------------------- update
    def _clamp(self, q: np.ndarray) -> np.ndarray:
        return np.clip(q, self.ctrl_range[:, 0], self.ctrl_range[:, 1])

    def command(self, q_desired: Sequence[float], dt: float) -> np.ndarray:
        """Slew the set point towards q_desired and write it to data.ctrl."""
        q_desired = self._clamp(np.asarray(q_desired, dtype=float))
        delta = q_desired - self.setpoint
        budget = self.max_joint_vel * float(dt)
        largest = float(np.max(np.abs(delta))) if delta.size else 0.0
        if largest > budget:
            delta *= budget / largest
        self.setpoint = self._clamp(self.setpoint + delta)
        self.data.ctrl[self.act_ids] = self.setpoint
        return self.setpoint.copy()

    def hold(self) -> None:
        """Keep the current set point (useful while the gripper actuates)."""
        self.data.ctrl[self.act_ids] = self.setpoint

    def tracking_error(self, q_desired: Sequence[float]) -> float:
        return float(np.max(np.abs(np.asarray(q_desired, dtype=float) - self.measured_qpos())))

    def is_settled(self, q_desired: Sequence[float], pos_tol: float = 0.02,
                   vel_tol: float = 0.12) -> bool:
        """True when the arm has reached the target and stopped moving."""
        return (
            self.tracking_error(q_desired) < pos_tol
            and float(np.max(np.abs(self.measured_qvel()))) < vel_tol
        )


class GripperController:
    """Position-controlled parallel gripper with tactile stall detection.

    The two fingers are coupled by an equality constraint in the MJCF, so a
    single actuator is enough. Closing is force-aware: as soon as both pads
    report contact and the finger stops travelling, the grasp is considered
    secure and the controller stops squeezing further.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        actuator_name: str = "a_grip",
        joint_name: str = "jf_left",
        touch_sensors: Sequence[str] = ("s_touch_left", "s_touch_right"),
        open_width: float = 0.036,
        closed_width: float = 0.002,
        speed: float = 0.14,
        contact_threshold: float = 0.35,
    ) -> None:
        self.model = model
        self.data = data
        self.act_id = model.actuator(actuator_name).id
        self.qpos_id = model.joint(joint_name).qposadr[0]
        self.qvel_id = model.joint(joint_name).dofadr[0]
        self.sensor_ids = [model.sensor(n).id for n in touch_sensors]
        self.sensor_adr = [model.sensor_adr[i] for i in self.sensor_ids]

        self.open_width = float(open_width)
        self.closed_width = float(closed_width)
        self.speed = float(speed)
        self.contact_threshold = float(contact_threshold)

        self.target = self.open_width
        self._closing = False

    # ------------------------------------------------------------------ state
    @property
    def width(self) -> float:
        """Single-finger travel; the physical opening is twice this value."""
        return float(self.data.qpos[self.qpos_id])

    @property
    def finger_speed(self) -> float:
        return float(abs(self.data.qvel[self.qvel_id]))

    def contact_forces(self) -> np.ndarray:
        return np.array([float(self.data.sensordata[a]) for a in self.sensor_adr])

    def in_contact(self) -> bool:
        return bool(np.all(self.contact_forces() > self.contact_threshold))

    def is_grasping(self) -> bool:
        """Both pads loaded and the fingers have stalled => object captured."""
        return self._closing and self.in_contact() and self.finger_speed < 0.01

    # ---------------------------------------------------------------- commands
    def open(self) -> None:
        self._closing = False
        self.target = self.open_width

    def close(self) -> None:
        self._closing = True
        self.target = self.closed_width

    def reset(self, opened: bool = True) -> None:
        self._closing = not opened
        self.target = self.open_width if opened else self.closed_width
        self.data.qpos[self.qpos_id] = self.target
        self.data.qvel[self.qvel_id] = 0.0
        self.data.ctrl[self.act_id] = self.target

    def update(self, dt: float) -> float:
        """Move the commanded width towards the target at a bounded speed."""
        current = float(self.data.ctrl[self.act_id])
        step = self.speed * float(dt)
        if self._closing and self.is_grasping():
            command = current  # stop squeezing once the grasp is secure
        else:
            command = current + np.clip(self.target - current, -step, step)
        command = float(np.clip(command, self.closed_width, self.open_width))
        self.data.ctrl[self.act_id] = command
        return command


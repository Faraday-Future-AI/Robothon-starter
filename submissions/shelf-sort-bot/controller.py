"""Kinematics and low-level control helpers for the Shelf Sort Bot workcell.

The module exposes two things:

* ArmKinematics - a damped least-squares differential inverse kinematics
  solver for the 5-DoF arm defined in scene.xml. It keeps the tool flange
  pointing straight down so that top-down grasps stay stable.
* Small utilities for reading named MuJoCo sensors and for driving the
  position actuators and the coupled parallel-jaw gripper.

Only mujoco and numpy are required.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5")
ARM_ACTUATORS = ("act_joint1", "act_joint2", "act_joint3", "act_joint4", "act_joint5")
GRIPPER_ACTUATOR = "act_gripper"

# Travel of a single finger. 0.0 is fully open, 0.0255 squeezes a 44 mm cube.
GRIPPER_OPEN = 0.0
GRIPPER_CLOSED = 0.0255

# A comfortable, singularity-free starting posture.
HOME_QPOS = np.array([0.0, -0.35, 1.05, -0.70, 0.0])


def _name2id(model, objtype, name):
    """Look up a MuJoCo object id and fail loudly when the name is unknown."""
    index = mujoco.mj_name2id(model, objtype, name)
    if index < 0:
        raise KeyError("'%s' is not defined in the model" % name)
    return index


def sensor(model, data, name):
    """Return the value of a named sensor as a numpy array."""
    sensor_id = _name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    address = model.sensor_adr[sensor_id]
    dimension = model.sensor_dim[sensor_id]
    return np.array(data.sensordata[address:address + dimension], dtype=float)


def down_frame(yaw: float) -> np.ndarray:
    """Rotation matrix whose local Z axis points down, spun by yaw."""
    z_axis = np.array([0.0, 0.0, -1.0])
    x_axis = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    y_axis = np.cross(z_axis, x_axis)
    return np.column_stack((x_axis, y_axis, z_axis))


def orientation_error(current: np.ndarray, desired: np.ndarray) -> np.ndarray:
    """Angular error vector (world frame) between two rotation matrices."""
    error = np.zeros(3)
    for axis in range(3):
        error += np.cross(current[:, axis], desired[:, axis])
    return 0.5 * error


@dataclass
class IKResult:
    """Outcome of a single inverse-kinematics query."""

    qpos: np.ndarray
    position_error: float
    orientation_error: float
    converged: bool


class ArmKinematics:
    """Differential IK plus actuator bookkeeping for the 5-DoF arm."""

    def __init__(
        self,
        model,
        data,
        site_name: str = "ee_site",
        damping: float = 0.10,
        max_joint_step: float = 0.05,
    ) -> None:
        self.model = model
        self.data = data

        self.site_id = _name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        joint_ids = [_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS]
        self.qpos_adr = np.array([model.jnt_qposadr[j] for j in joint_ids])
        self.dof_adr = np.array([model.jnt_dofadr[j] for j in joint_ids])
        self.joint_range = np.array([model.jnt_range[j] for j in joint_ids])

        self.arm_actuators = np.array(
            [_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_ACTUATORS]
        )
        self.gripper_actuator = _name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, GRIPPER_ACTUATOR
        )

        self.damping = damping
        self.max_joint_step = max_joint_step

        # Scratch state used by the IK loop so the simulated state is untouched.
        self._scratch = mujoco.MjData(model)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    # ------------------------------------------------------------------ state
    @property
    def arm_qpos(self) -> np.ndarray:
        return np.array(self.data.qpos[self.qpos_adr], dtype=float)

    @property
    def ee_position(self) -> np.ndarray:
        return np.array(self.data.site_xpos[self.site_id], dtype=float)

    @property
    def ee_rotation(self) -> np.ndarray:
        return np.array(self.data.site_xmat[self.site_id], dtype=float).reshape(3, 3)

    @property
    def gripper_travel(self) -> float:
        return float(self.data.ctrl[self.gripper_actuator])

    # --------------------------------------------------------------- commands
    def command_arm(self, qpos) -> None:
        """Send a joint-space set-point to the position actuators."""
        target = np.clip(qpos, self.joint_range[:, 0], self.joint_range[:, 1])
        self.data.ctrl[self.arm_actuators] = target

    def command_gripper(self, travel: float) -> None:
        """Send a finger-travel set-point to the coupled gripper actuator."""
        low, high = self.model.actuator_ctrlrange[self.gripper_actuator]
        self.data.ctrl[self.gripper_actuator] = float(np.clip(travel, low, high))

    def set_home(self, qpos=None) -> None:
        """Move the arm to the home posture and reset every set-point."""
        qpos = HOME_QPOS if qpos is None else np.asarray(qpos, dtype=float)
        self.data.qpos[self.qpos_adr] = qpos
        self.data.qvel[self.dof_adr] = 0.0
        self.command_arm(qpos)
        self.command_gripper(GRIPPER_OPEN)
        mujoco.mj_forward(self.model, self.data)

    # ----------------------------------------------------------- inverse kin.
    def solve(
        self,
        target_position,
        yaw: float = 0.0,
        seed=None,
        iterations: int = 300,
        position_tolerance: float = 8e-4,
        rotation_tolerance: float = 3e-2,
        rotation_weight: float = 0.35,
    ) -> IKResult:
        """Damped least-squares IK towards a Cartesian point, tool pointing down."""
        target_position = np.asarray(target_position, dtype=float)
        desired_rotation = down_frame(yaw)

        scratch = self._scratch
        scratch.qpos[:] = self.data.qpos
        scratch.qvel[:] = 0.0
        if seed is not None:
            scratch.qpos[self.qpos_adr] = np.asarray(seed, dtype=float)

        position_error_norm = float("inf")
        rotation_error_norm = float("inf")

        for _ in range(iterations):
            mujoco.mj_kinematics(self.model, scratch)
            mujoco.mj_comPos(self.model, scratch)

            position_error = target_position - scratch.site_xpos[self.site_id]
            rotation = np.array(scratch.site_xmat[self.site_id]).reshape(3, 3)
            rotation_error = orientation_error(rotation, desired_rotation)

            position_error_norm = float(np.linalg.norm(position_error))
            rotation_error_norm = float(np.linalg.norm(rotation_error))
            if (
                position_error_norm < position_tolerance
                and rotation_error_norm < rotation_tolerance
            ):
                break

            mujoco.mj_jacSite(self.model, scratch, self._jacp, self._jacr, self.site_id)
            jacobian = np.vstack(
                (
                    self._jacp[:, self.dof_adr],
                    rotation_weight * self._jacr[:, self.dof_adr],
                )
            )
            residual = np.concatenate((position_error, rotation_weight * rotation_error))

            lhs = jacobian @ jacobian.T + (self.damping ** 2) * np.eye(6)
            delta = jacobian.T @ np.linalg.solve(lhs, residual)
            delta = np.clip(delta, -self.max_joint_step, self.max_joint_step)

            updated = scratch.qpos[self.qpos_adr] + delta
            scratch.qpos[self.qpos_adr] = np.clip(
                updated, self.joint_range[:, 0], self.joint_range[:, 1]
            )

        converged = (
            position_error_norm < position_tolerance
            and rotation_error_norm < rotation_tolerance
        )
        return IKResult(
            qpos=np.array(scratch.qpos[self.qpos_adr], dtype=float),
            position_error=position_error_norm,
            orientation_error=rotation_error_norm,
            converged=converged,
        )

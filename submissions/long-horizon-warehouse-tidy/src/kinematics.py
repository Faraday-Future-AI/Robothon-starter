"""Differential inverse kinematics for the Tidy-Arm.

The solver is a damped-least-squares (DLS) Newton step on the 6-D task error of
the `ee_site` frame.  Two details matter for reliable top-down grasping:

* the error contains **position and orientation**, so the jaws stay vertical and
  the approach axis is always aligned with the parcel;
* all iterations run on a scratch `MjData`, therefore solving IK never disturbs
  the simulated state (no cheating by teleporting the robot).
"""
from __future__ import annotations

from typing import Sequence, Tuple

import mujoco
import numpy as np

#: Actuated arm joints, ordered from base to wrist.
ARM_JOINTS: Tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
)


def top_down_orientation(yaw: float) -> np.ndarray:
    """Rotation matrix for a top-down tool pose.

    The tool z axis (the approach axis of the gripper) points straight down and
    the jaw-opening axis is rotated by `yaw` around the world z axis.
    """
    cos_y, sin_y = float(np.cos(yaw)), float(np.sin(yaw))
    rot_z = np.array([[cos_y, -sin_y, 0.0], [sin_y, cos_y, 0.0], [0.0, 0.0, 1.0]])
    flip = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    return rot_z @ flip


def nearest_grasp_yaw(parcel_yaw: float, approach_yaw: float) -> float:
    """Pick the parcel face that requires the smallest wrist rotation.

    A cube looks identical every 90 degrees, so we are free to choose the
    equivalent yaw that is closest to the radial approach direction.
    """
    candidates = parcel_yaw + np.arange(-4, 5) * (np.pi / 2.0)
    deltas = np.abs(np.arctan2(np.sin(candidates - approach_yaw), np.cos(candidates - approach_yaw)))
    return float(candidates[int(np.argmin(deltas))])


def quaternion_yaw(quat: Sequence[float]) -> float:
    """Yaw angle (rotation about world z) encoded in a w-x-y-z quaternion."""
    w, x, y, z = (float(v) for v in quat)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


class ArmKinematics:
    """Forward/inverse kinematics helper bound to a single MuJoCo model."""

    def __init__(self, model: mujoco.MjModel, site_name: str = "ee_site",
                 joint_names: Sequence[str] = ARM_JOINTS) -> None:
        self.model = model
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self.site_id < 0:
            raise ValueError("site '" + site_name + "' is missing from the model")

        joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
        if min(joint_ids) < 0:
            raise ValueError("unknown joint in " + repr(tuple(joint_names)))
        self.joint_names = tuple(joint_names)
        self.joint_ids = np.asarray(joint_ids, dtype=int)
        self.qpos_ids = np.asarray([model.jnt_qposadr[j] for j in joint_ids], dtype=int)
        self.dof_ids = np.asarray([model.jnt_dofadr[j] for j in joint_ids], dtype=int)
        self.lower = model.jnt_range[self.joint_ids, 0].copy()
        self.upper = model.jnt_range[self.joint_ids, 1].copy()

        self._scratch = mujoco.MjData(model)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    # ------------------------------------------------------------------ FK
    def site_pose(self, data: mujoco.MjData) -> Tuple[np.ndarray, np.ndarray]:
        """Return the (position, 3x3 rotation) of the end-effector site."""
        return (data.site_xpos[self.site_id].copy(),
                data.site_xmat[self.site_id].reshape(3, 3).copy())

    def joint_positions(self, data: mujoco.MjData) -> np.ndarray:
        return data.qpos[self.qpos_ids].copy()

    # ------------------------------------------------------------------ IK
    def solve(self, q_seed: Sequence[float], target_pos: Sequence[float], target_mat: np.ndarray,
              max_iters: int = 250, pos_tol: float = 1.0e-4, rot_tol: float = 2.0e-3,
              damping: float = 0.08, rot_weight: float = 0.55,
              step_scale: float = 0.85) -> Tuple[np.ndarray, float, float]:
        """Solve IK for a full 6-D pose.

        Returns `(q, position_error, orientation_error)`; the joint vector is
        always clipped to the MJCF joint limits, so it can be fed straight into
        the position actuators.
        """
        q = np.clip(np.asarray(q_seed, dtype=float).copy(), self.lower, self.upper)
        data = self._scratch
        target_pos = np.asarray(target_pos, dtype=float)

        target_quat = np.zeros(4)
        mujoco.mju_mat2Quat(target_quat, np.asarray(target_mat, dtype=float).reshape(9))
        site_quat = np.zeros(4)
        site_quat_inv = np.zeros(4)
        err_quat = np.zeros(4)
        err_rot = np.zeros(3)
        err_pos = np.zeros(3)

        for _ in range(max_iters):
            data.qpos[self.qpos_ids] = q
            mujoco.mj_kinematics(self.model, data)
            mujoco.mj_comPos(self.model, data)

            err_pos[:] = target_pos - data.site_xpos[self.site_id]
            mujoco.mju_mat2Quat(site_quat, data.site_xmat[self.site_id])
            mujoco.mju_negQuat(site_quat_inv, site_quat)
            mujoco.mju_mulQuat(err_quat, target_quat, site_quat_inv)
            mujoco.mju_quat2Vel(err_rot, err_quat, 1.0)

            pos_err = float(np.linalg.norm(err_pos))
            rot_err = float(np.linalg.norm(err_rot))
            if pos_err < pos_tol and rot_err < rot_tol:
                break

            mujoco.mj_jacSite(self.model, data, self._jacp, self._jacr, self.site_id)
            jac = np.vstack((self._jacp[:, self.dof_ids], rot_weight * self._jacr[:, self.dof_ids]))
            err = np.concatenate((err_pos, rot_weight * err_rot))
            lhs = jac @ jac.T + (damping ** 2) * np.eye(6)
            dq = jac.T @ np.linalg.solve(lhs, err)
            q = np.clip(q + step_scale * dq, self.lower, self.upper)

        return q, pos_err, rot_err

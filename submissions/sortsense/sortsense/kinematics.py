"""Differential inverse kinematics for the SortSense arm.

The arm in `scene.xml` is a plain 6-DoF serial chain, so instead of hand-deriving
an analytical solution we use MuJoCo's own site Jacobian with a damped
least-squares (Levenberg-Marquardt) step plus a null-space bias that keeps the
posture close to a preferred rest pose.  The solver therefore stays valid if a
link length in the MJCF is changed: nothing in this file has to be touched.

Only kinematics are evaluated (`mj_kinematics` + `mj_comPos`) on a scratch
`MjData`, so calling the solver never disturbs the running simulation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import mujoco
import numpy as np


def tool_down_quat(yaw: float) -> np.ndarray:
    """Quaternion of a tool frame whose +z axis points straight down.

    `yaw` rotates the jaw closing direction about the world z axis.
    """
    q_yaw = np.zeros(4)
    q_flip = np.zeros(4)
    out = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q_yaw, np.array([0.0, 0.0, 1.0]), float(yaw))
    mujoco.mju_axisAngle2Quat(q_flip, np.array([0.0, 1.0, 0.0]), math.pi)
    mujoco.mju_mulQuat(out, q_yaw, q_flip)
    return out


@dataclass
class IKSolution:
    """Result of a single :meth:`DifferentialIK.solve` call."""

    qpos: np.ndarray
    pos_error: float
    rot_error: float
    iterations: int
    converged: bool

    def summary(self) -> str:
        state = "ok" if self.converged else "NOT converged"
        return (f"IK {state}: {self.iterations} it, "
                f"pos {self.pos_error * 1e3:.2f} mm, rot {math.degrees(self.rot_error):.2f} deg")


class DifferentialIK:
    """Damped least-squares Cartesian IK for one site of a MuJoCo model."""

    def __init__(
        self,
        model: mujoco.MjModel,
        site_name: str,
        joint_names: Sequence[str],
        *,
        damping: float = 0.06,
        max_step: float = 0.30,
        nullspace_gain: float = 0.04,
        rot_weight: float = 0.7,
        rest_pose: Iterable[float] | None = None,
    ) -> None:
        self.model = model
        self._scratch = mujoco.MjData(model)

        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self.site_id < 0:
            raise ValueError(f"site '{site_name}' not found in the model")

        joint_ids, dof_ids, qpos_ids = [], [], []
        for name in joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise ValueError(f"joint '{name}' not found in the model")
            joint_ids.append(jid)
            dof_ids.append(int(model.jnt_dofadr[jid]))
            qpos_ids.append(int(model.jnt_qposadr[jid]))

        self.joint_ids = np.asarray(joint_ids, dtype=int)
        self.dof_ids = np.asarray(dof_ids, dtype=int)
        self.qpos_ids = np.asarray(qpos_ids, dtype=int)
        self.n = len(joint_ids)

        self.lower = model.jnt_range[self.joint_ids, 0].astype(float).copy()
        self.upper = model.jnt_range[self.joint_ids, 1].astype(float).copy()

        self.damping = float(damping)
        self.max_step = float(max_step)
        self.nullspace_gain = float(nullspace_gain)
        self.rot_weight = float(rot_weight)
        self.rest_pose = (
            np.zeros(self.n) if rest_pose is None
            else np.asarray(list(rest_pose), dtype=float).copy()
        )

    # ------------------------------------------------------------------ helpers
    def _forward(self, q: np.ndarray) -> None:
        data = self._scratch
        data.qpos[self.qpos_ids] = q
        mujoco.mj_kinematics(self.model, data)
        mujoco.mj_comPos(self.model, data)

    def _site_error(self, target_pos: np.ndarray, target_quat: np.ndarray):
        data = self._scratch
        pos_err = np.asarray(target_pos, dtype=float) - data.site_xpos[self.site_id]

        cur_quat = np.zeros(4)
        neg_quat = np.zeros(4)
        delta = np.zeros(4)
        rot_err = np.zeros(3)
        mujoco.mju_mat2Quat(cur_quat, data.site_xmat[self.site_id])
        mujoco.mju_negQuat(neg_quat, cur_quat)
        mujoco.mju_mulQuat(delta, np.asarray(target_quat, dtype=float), neg_quat)
        mujoco.mju_quat2Vel(rot_err, delta, 1.0)
        return pos_err, rot_err

    # -------------------------------------------------------------------- solve
    def solve(
        self,
        target_pos: Sequence[float],
        target_quat: Sequence[float],
        q_init: Sequence[float],
        *,
        max_iter: int = 150,
        pos_tol: float = 5.0e-4,
        rot_tol: float = 8.0e-3,
    ) -> IKSolution:
        q = np.clip(np.asarray(list(q_init), dtype=float), self.lower, self.upper)
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        eye6 = np.eye(6)
        eye_n = np.eye(self.n)

        pos_norm = rot_norm = float("inf")
        iteration = 0
        for iteration in range(1, max_iter + 1):
            self._forward(q)
            pos_err, rot_err = self._site_error(target_pos, target_quat)
            pos_norm = float(np.linalg.norm(pos_err))
            rot_norm = float(np.linalg.norm(rot_err))
            if pos_norm < pos_tol and rot_norm < rot_tol:
                break

            mujoco.mj_jacSite(self.model, self._scratch, jacp, jacr, self.site_id)
            jac = np.vstack((jacp[:, self.dof_ids], self.rot_weight * jacr[:, self.dof_ids]))
            err = np.concatenate((pos_err, self.rot_weight * rot_err))

            jjt = jac @ jac.T + (self.damping ** 2) * eye6
            dq = jac.T @ np.linalg.solve(jjt, err)

            if self.nullspace_gain > 0.0:
                pinv = jac.T @ np.linalg.inv(jjt)
                dq += (eye_n - pinv @ jac) @ (self.nullspace_gain * (self.rest_pose - q))

            norm = float(np.linalg.norm(dq))
            if norm > self.max_step:
                dq *= self.max_step / norm
            q = np.clip(q + dq, self.lower, self.upper)

        converged = pos_norm < pos_tol * 4.0 and rot_norm < rot_tol * 4.0
        return IKSolution(q, pos_norm, rot_norm, iteration, converged)

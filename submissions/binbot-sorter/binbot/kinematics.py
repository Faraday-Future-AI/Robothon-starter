"""Differential inverse kinematics for the BinBot 6-DoF arm.

The solver is a damped-least-squares (DLS) Jacobian solver with a null-space
posture term. It always runs on a private copy of MjData, so calling it never
perturbs the live simulation state - handy when the same solver is shared by an
autonomous policy and a teleoperation loop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import mujoco
import numpy as np


@dataclass
class IKResult:
    """Outcome of a single DiffIK.solve call."""

    qpos: np.ndarray
    pos_error: float
    rot_error: float
    iterations: int
    converged: bool


class DiffIK:
    """Damped-least-squares differential IK for a serial sub-chain.

    Parameters
    ----------
    model:
        A compiled mujoco.MjModel.
    joint_names:
        Ordered names of the actuated joints the solver is allowed to move.
    site_name:
        Name of the site treated as the end effector.
    damping:
        Levenberg-Marquardt damping. Larger values trade accuracy for
        stability near kinematic singularities.
    rest_pose:
        Posture that the null-space term is pulled towards; it keeps the
        elbow tidy and makes repeated solves deterministic.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        joint_names: Sequence[str],
        site_name: str = "grasp_site",
        damping: float = 6e-2,
        rot_weight: float = 0.45,
        nullspace_gain: float = 0.03,
        max_joint_step: float = 0.10,
        rest_pose: Sequence[float] | None = None,
    ) -> None:
        self.model = model
        self._scratch = mujoco.MjData(model)

        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self.site_id < 0:
            raise ValueError(f"site {site_name!r} does not exist in the model")

        self.joint_names = list(joint_names)
        self.dof_ids = np.array([model.joint(n).dofadr[0] for n in self.joint_names])
        self.qpos_ids = np.array([model.joint(n).qposadr[0] for n in self.joint_names])
        self.limits = np.array([model.joint(n).range for n in self.joint_names])

        self.damping = float(damping)
        self.rot_weight = float(rot_weight)
        self.nullspace_gain = float(nullspace_gain)
        self.max_joint_step = float(max_joint_step)

        n_joints = len(self.joint_names)
        self.rest_pose = (
            np.zeros(n_joints)
            if rest_pose is None
            else np.asarray(rest_pose, dtype=float).copy()
        )

        self._jac_p = np.zeros((3, model.nv))
        self._jac_r = np.zeros((3, model.nv))
        self._eye6 = np.eye(6)
        self._eye_n = np.eye(n_joints)

    # ------------------------------------------------------------------ utils
    @property
    def n_joints(self) -> int:
        return len(self.joint_names)

    def clip_to_limits(self, q: np.ndarray) -> np.ndarray:
        """Clamp a joint vector into the model's joint ranges."""
        return np.clip(q, self.limits[:, 0], self.limits[:, 1])

    def forward(self, q: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """Return the (position, 3x3 rotation) of the tool site for a pose q."""
        self._scratch.qpos[self.qpos_ids] = np.asarray(q, dtype=float)
        mujoco.mj_kinematics(self.model, self._scratch)
        mujoco.mj_comPos(self.model, self._scratch)
        pos = self._scratch.site_xpos[self.site_id].copy()
        mat = self._scratch.site_xmat[self.site_id].reshape(3, 3).copy()
        return pos, mat

    @staticmethod
    def top_down_quat(yaw: float = 0.0) -> np.ndarray:
        """Quaternion for a tool pointing straight down, spun by yaw radians.

        A pitch of pi about +Y flips the tool axis from +Z to -Z; the extra
        yaw about +Z lets the policy align the fingers with a cube face.
        """
        flip = np.array([0.0, 0.0, 1.0, 0.0])
        spin = np.array([np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)])
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, spin, flip)
        return out

    # ----------------------------------------------------------------- solver
    def solve(
        self,
        target_pos: Sequence[float],
        target_quat: Sequence[float] | None = None,
        q_init: Sequence[float] | None = None,
        max_iters: int = 150,
        pos_tol: float = 8e-4,
        rot_tol: float = 2.0e-2,
    ) -> IKResult:
        """Iteratively drive the tool site to a Cartesian pose target."""
        q = (
            self.rest_pose.copy()
            if q_init is None
            else np.asarray(q_init, dtype=float).copy()
        )
        q = self.clip_to_limits(q)

        target_pos = np.asarray(target_pos, dtype=float)
        if target_quat is not None:
            target_quat = np.asarray(target_quat, dtype=float)

        err = np.zeros(6)
        site_quat = np.zeros(4)
        quat_conj = np.zeros(4)
        quat_err = np.zeros(4)
        rot_vel = np.zeros(3)

        pos_error = float("inf")
        rot_error = float("inf")

        for iteration in range(max_iters):
            self._scratch.qpos[self.qpos_ids] = q
            mujoco.mj_kinematics(self.model, self._scratch)
            mujoco.mj_comPos(self.model, self._scratch)

            err[:3] = target_pos - self._scratch.site_xpos[self.site_id]
            pos_error = float(np.linalg.norm(err[:3]))

            if target_quat is None:
                err[3:] = 0.0
                rot_error = 0.0
            else:
                mujoco.mju_mat2Quat(site_quat, self._scratch.site_xmat[self.site_id])
                mujoco.mju_negQuat(quat_conj, site_quat)
                mujoco.mju_mulQuat(quat_err, target_quat, quat_conj)
                mujoco.mju_quat2Vel(rot_vel, quat_err, 1.0)
                rot_error = float(np.linalg.norm(rot_vel))
                err[3:] = self.rot_weight * rot_vel

            if pos_error < pos_tol and rot_error < rot_tol:
                return IKResult(q.copy(), pos_error, rot_error, iteration, True)

            mujoco.mj_jacSite(
                self.model, self._scratch, self._jac_p, self._jac_r, self.site_id
            )
            jac = np.vstack(
                (self._jac_p[:, self.dof_ids], self._jac_r[:, self.dof_ids])
            )

            # Damped pseudo-inverse:  J^T (J J^T + lambda^2 I)^-1
            gram = jac @ jac.T + (self.damping ** 2) * self._eye6
            jac_pinv = jac.T @ np.linalg.inv(gram)

            dq = jac_pinv @ err
            if self.nullspace_gain > 0.0:
                projector = self._eye_n - jac_pinv @ jac
                dq = dq + self.nullspace_gain * (projector @ (self.rest_pose - q))

            # Uniform scaling keeps the Cartesian direction of the step intact.
            largest = float(np.max(np.abs(dq))) if dq.size else 0.0
            if largest > self.max_joint_step:
                dq *= self.max_joint_step / largest

            q = self.clip_to_limits(q + dq)

        return IKResult(q.copy(), pos_error, rot_error, max_iters, False)


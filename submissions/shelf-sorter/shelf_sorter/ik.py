"""Damped least-squares differential inverse kinematics.

The solver operates on a private scratch MjData object, so calling it never
perturbs the live simulation state. Joint limits are respected at every
iteration and the step length is clamped, which keeps the solver stable near
singular configurations (for example when the arm is fully stretched towards
the far end of the in-feed strip).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import mujoco
import numpy as np


def quaternion_error(target_quat: np.ndarray, current_quat: np.ndarray) -> np.ndarray:
    """Return the world-frame rotation vector that maps current onto target."""
    conjugate = np.zeros(4)
    mujoco.mju_negQuat(conjugate, current_quat)
    delta = np.zeros(4)
    mujoco.mju_mulQuat(delta, target_quat, conjugate)
    rotation_vector = np.zeros(3)
    mujoco.mju_quat2Vel(rotation_vector, delta, 1.0)
    return rotation_vector


@dataclass
class IKConfig:
    """Tuning knobs for the DifferentialIK solver."""

    damping: float = 0.06
    max_iterations: int = 160
    position_tolerance: float = 1.2e-3
    orientation_tolerance: float = 2.0e-2
    max_joint_step: float = 0.10
    position_weight: float = 1.0
    orientation_weight: float = 0.35


class DifferentialIK:
    """Resolved-rate IK for a named site driven by a subset of hinge joints."""

    def __init__(
        self,
        model: mujoco.MjModel,
        site_name: str,
        joint_names: Sequence[str],
        config: IKConfig | None = None,
    ) -> None:
        self.model = model
        self.config = config or IKConfig()

        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self.site_id < 0:
            raise ValueError("site not found in model: " + site_name)

        joint_ids = []
        for name in joint_names:
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0:
                raise ValueError("joint not found in model: " + name)
            joint_ids.append(joint_id)

        self.joint_ids = np.asarray(joint_ids, dtype=int)
        self.dof_ids = np.asarray([model.jnt_dofadr[j] for j in self.joint_ids], dtype=int)
        self.qpos_ids = np.asarray([model.jnt_qposadr[j] for j in self.joint_ids], dtype=int)
        self.lower_limits = model.jnt_range[self.joint_ids, 0].copy()
        self.upper_limits = model.jnt_range[self.joint_ids, 1].copy()

        self._scratch = mujoco.MjData(model)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    @property
    def n_joints(self) -> int:
        return int(self.joint_ids.size)

    def solve(
        self,
        data: mujoco.MjData,
        target_pos: Iterable[float],
        target_quat: Iterable[float] | None = None,
        seed: Iterable[float] | None = None,
    ):
        """Solve for joint angles that place the site at the requested pose.

        Returns the joint vector and a flag telling whether the requested
        tolerances were met within the iteration budget.
        """
        cfg = self.config
        target_pos = np.asarray(target_pos, dtype=float)
        target_quat = None if target_quat is None else np.asarray(target_quat, dtype=float)

        scratch = self._scratch
        scratch.qpos[:] = data.qpos
        scratch.qvel[:] = 0.0
        if seed is not None:
            scratch.qpos[self.qpos_ids] = np.asarray(seed, dtype=float)

        site_quat = np.zeros(4)
        rotation_error = np.zeros(3)
        converged = False

        for _ in range(cfg.max_iterations):
            mujoco.mj_kinematics(self.model, scratch)
            mujoco.mj_comPos(self.model, scratch)

            position_error = target_pos - scratch.site_xpos[self.site_id]
            position_ok = float(np.linalg.norm(position_error)) < cfg.position_tolerance

            if target_quat is None:
                orientation_ok = True
            else:
                mujoco.mju_mat2Quat(site_quat, scratch.site_xmat[self.site_id])
                rotation_error = quaternion_error(target_quat, site_quat)
                orientation_ok = float(np.linalg.norm(rotation_error)) < cfg.orientation_tolerance

            if position_ok and orientation_ok:
                converged = True
                break

            mujoco.mj_jacSite(self.model, scratch, self._jacp, self._jacr, self.site_id)
            jac_pos = cfg.position_weight * self._jacp[:, self.dof_ids]

            if target_quat is None:
                jacobian = jac_pos
                error = cfg.position_weight * position_error
            else:
                jac_rot = cfg.orientation_weight * self._jacr[:, self.dof_ids]
                jacobian = np.vstack((jac_pos, jac_rot))
                error = np.concatenate(
                    (cfg.position_weight * position_error, cfg.orientation_weight * rotation_error)
                )

            regulariser = (cfg.damping ** 2) * np.eye(jacobian.shape[0])
            delta_q = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + regulariser, error)

            step_norm = float(np.linalg.norm(delta_q))
            if step_norm > cfg.max_joint_step:
                delta_q *= cfg.max_joint_step / step_norm

            proposal = scratch.qpos[self.qpos_ids] + delta_q
            scratch.qpos[self.qpos_ids] = np.clip(proposal, self.lower_limits, self.upper_limits)

        return scratch.qpos[self.qpos_ids].copy(), converged

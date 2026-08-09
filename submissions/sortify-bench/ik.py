"""Damped least-squares differential inverse kinematics for Sortify-Bench.

The solver works on a scratch MjData object, so it never perturbs the live
simulation state, and every iterate is clamped to the joint limits declared in
the MJCF.  It solves for position only, or for a full 6-D pose when a target
quaternion is supplied.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass
class IKSettings:
    damping: float = 0.06       # DLS regularisation term
    rot_weight: float = 0.7     # weight of the orientation error block
    max_step: float = 0.05      # max |dq| per iteration [rad]
    pos_tol: float = 1.5e-3     # position convergence [m]
    rot_tol: float = 2.0e-2     # orientation convergence [rad]
    max_iters: int = 200


class DiffIK:
    """Site-space IK over a chosen subset of joints."""

    def __init__(self, model, site, joints, settings=None):
        self.model = model
        self.settings = settings or IKSettings()

        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)
        if self.site_id < 0:
            raise ValueError("unknown site: " + site)

        ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints]
        if min(ids) < 0:
            raise ValueError("unknown joint in " + repr(tuple(joints)))
        self.joint_ids = np.asarray(ids)
        self.qadr = model.jnt_qposadr[self.joint_ids]     # qpos indices
        self.vadr = model.jnt_dofadr[self.joint_ids]      # dof (Jacobian) indices
        self.lower = model.jnt_range[self.joint_ids, 0]
        self.upper = model.jnt_range[self.joint_ids, 1]

        self._scratch = mujoco.MjData(model)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    @staticmethod
    def top_down_quat(yaw: float = 0.0) -> np.ndarray:
        """Quaternion of a gripper pointing straight down, spun by yaw [rad]."""
        flip = np.array([0.0, 0.0, 1.0, 0.0])            # 180 deg about +Y
        spin = np.zeros(4)
        mujoco.mju_axisAngle2Quat(spin, np.array([0.0, 0.0, 1.0]), yaw)
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, spin, flip)
        return out

    def solve(self, data, target_pos, target_quat=None, q_seed=None):
        """Return (joint configuration, final position error).

        data      live MjData, used as the starting configuration
        target_pos    desired site position in world coordinates
        target_quat   optional desired site orientation (w, x, y, z)
        q_seed        optional warm start for the controlled joints
        """
        cfg = self.settings
        d = self._scratch
        d.qpos[:] = data.qpos
        d.qvel[:] = 0.0
        if q_seed is not None:
            d.qpos[self.qadr] = np.clip(q_seed, self.lower, self.upper)

        target_pos = np.asarray(target_pos, dtype=float)
        err = np.zeros(6)
        site_quat = np.zeros(4)
        dquat = np.zeros(4)
        omega = np.zeros(3)

        for _ in range(cfg.max_iters):
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)

            err[:3] = target_pos - d.site_xpos[self.site_id]
            if target_quat is None:
                rows = 3
                residual_rot = 0.0
            else:
                mujoco.mju_mat2Quat(site_quat, d.site_xmat[self.site_id])
                mujoco.mju_negQuat(site_quat, site_quat)
                mujoco.mju_mulQuat(dquat, np.asarray(target_quat, dtype=float), site_quat)
                mujoco.mju_quat2Vel(omega, dquat, 1.0)
                err[3:] = omega
                rows = 6
                residual_rot = float(np.linalg.norm(omega))

            if np.linalg.norm(err[:3]) < cfg.pos_tol and residual_rot < cfg.rot_tol:
                break

            mujoco.mj_jacSite(self.model, d, self._jacp, self._jacr, self.site_id)
            if rows == 3:
                jac = self._jacp[:, self.vadr]
                e = err[:3]
            else:
                jac = np.vstack((self._jacp, self._jacr))[:, self.vadr]
                e = err.copy()
                e[3:] *= cfg.rot_weight

            reg = (cfg.damping ** 2) * np.eye(rows)
            dq = jac.T @ np.linalg.solve(jac @ jac.T + reg, e)
            norm = float(np.linalg.norm(dq))
            if norm > cfg.max_step:
                dq *= cfg.max_step / norm
            d.qpos[self.qadr] = np.clip(d.qpos[self.qadr] + dq, self.lower, self.upper)

        return d.qpos[self.qadr].copy(), float(np.linalg.norm(err[:3]))

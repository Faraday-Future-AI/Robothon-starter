"""Arm kinematics: Jacobians, pose error, and damped-least-squares IK.

Runs on a scratch MjData, so calling it never perturbs the live simulation. Used
for posture targets and for checking that a pose is reachable before a skill
commits to it — a reach failure that is caught here is a planning result, not a
fault, and the monitor should never see it.
"""

from __future__ import annotations

import mujoco
import numpy as np


def site_jacobian(model, data, site_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Translational and rotational Jacobians of a site (each 3 x nv)."""
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
    return jacp, jacr


def orientation_error(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rotation vector taking `current` to `target` (both 3x3), world frame.

    Uses the quaternion difference rather than the common skew-symmetric
    approximation, so it stays correct for large angles instead of degenerating
    near 180°.
    """
    q_cur = np.zeros(4)
    q_tgt = np.zeros(4)
    mujoco.mju_mat2Quat(q_cur, current.flatten())
    mujoco.mju_mat2Quat(q_tgt, target.flatten())
    q_err = np.zeros(4)
    q_cur_inv = np.zeros(4)
    mujoco.mju_negQuat(q_cur_inv, q_cur)
    mujoco.mju_mulQuat(q_err, q_tgt, q_cur_inv)
    rotvec = np.zeros(3)
    mujoco.mju_quat2Vel(rotvec, q_err, 1.0)
    return rotvec


def pose_error(
    cur_pos: np.ndarray,
    cur_mat: np.ndarray,
    tgt_pos: np.ndarray,
    tgt_mat: np.ndarray | None,
) -> np.ndarray:
    """6-vector [translation; rotation] error, world frame."""
    err = np.zeros(6)
    err[:3] = np.asarray(tgt_pos) - np.asarray(cur_pos)
    if tgt_mat is not None:
        err[3:] = orientation_error(cur_mat, tgt_mat)
    return err


def look_along(x_axis: np.ndarray, up_hint: np.ndarray | None = None) -> np.ndarray:
    """Build a tool frame whose x axis (the approach direction) is `x_axis`.

    The gripper closes along its own y axis, so y is chosen perpendicular to the
    approach and as horizontal as possible. For a top-down grasp on an upright
    part that puts the pads on opposite sides of the barrel.
    """
    x = np.asarray(x_axis, dtype=float)
    x /= np.linalg.norm(x) + 1e-12
    hint = np.array([0.0, 0.0, 1.0]) if up_hint is None else np.asarray(up_hint, dtype=float)
    if abs(float(x @ hint)) > 0.95:
        hint = np.array([0.0, 1.0, 0.0])
    y = np.cross(hint, x)
    y /= np.linalg.norm(y) + 1e-12
    z = np.cross(x, y)
    return np.column_stack([x, y, z])


class ArmIK:
    """Damped-least-squares IK over the six arm joints.

    The floating base is held at whatever pose the live data has: we are solving
    "given where the vehicle is right now, what joint angles put the tool there".
    The controller re-solves as the vehicle drifts, which is why an open-loop IK
    solution is never trusted on its own.
    """

    def __init__(self, cell, damping: float = 0.08):
        self.cell = cell
        self.damping = damping
        self.scratch = mujoco.MjData(cell.model)

    #: Seeds tried in addition to the current pose. A single descent from the
    #: current configuration reliably parks against the shoulder-pitch stop for
    #: targets that need the elbow folded, and then reports a 40 mm miss as if the
    #: pose were unreachable. These cover elbow-up/elbow-down and both shoulder
    #: branches, which is enough to find a valid arm posture anywhere in the
    #: working envelope.
    #: Deterministic seeds for this arm's geometry (links along z, shoulder pitch
    #: about y), plus random restarts. Seeds transplanted from a differently-shaped
    #: arm are worse than useless: they look like they work, because most targets
    #: solve from the current pose anyway, and then quietly miss by 24 mm on the
    #: two poses at the edge of the envelope.
    SEEDS = (
        (0.0, -0.7, 1.2, 0.0, 1.1, 0.0),
        (0.0, -1.1, 1.6, 0.0, 1.1, 0.0),
        (0.0, -0.4, 0.8, 0.0, 1.2, 0.0),
        (0.0, -1.5, 2.0, 0.0, 1.0, 0.0),
        (0.0, -0.2, 1.8, 0.0, 0.9, 0.0),
    )
    #: Random restarts if the fixed seeds all stall. Seeded, so a solve is
    #: reproducible run to run.
    RANDOM_RESTARTS = 12

    def solve(
        self,
        target_pos: np.ndarray,
        target_mat: np.ndarray | None = None,
        q_init: np.ndarray | None = None,
        iters: int = 220,
        pos_tol: float = 5e-4,
        rot_tol: float = 8e-3,
        step_limit: float = 0.12,
    ) -> tuple[np.ndarray, float, float]:
        """Best of several restarts; returns (arm_q, position_error, rot_error)."""
        starts = [self.cell.arm_q if q_init is None else np.asarray(q_init, dtype=float)]
        starts += [np.array(seed) for seed in self.SEEDS]
        m = self.cell.model
        lo = np.array([m.jnt_range[m.joint(f"j{i + 1}").id, 0] for i in range(6)])
        hi = np.array([m.jnt_range[m.joint(f"j{i + 1}").id, 1] for i in range(6)])
        rng = np.random.default_rng(0)
        starts += [rng.uniform(lo * 0.7, hi * 0.7) for _ in range(self.RANDOM_RESTARTS)]

        best = None
        for start in starts:
            q, pe, re = self._descend(
                target_pos, target_mat, start, iters, pos_tol, rot_tol, step_limit
            )
            score = pe + 0.05 * re
            if best is None or score < best[0]:
                best = (score, q, pe, re)
            if pe < pos_tol and (target_mat is None or re < rot_tol):
                break
        _, q, pe, re = best
        return q, pe, re

    def _descend(
        self,
        target_pos: np.ndarray,
        target_mat: np.ndarray | None,
        q_init: np.ndarray,
        iters: int,
        pos_tol: float,
        rot_tol: float,
        step_limit: float,
    ) -> tuple[np.ndarray, float, float]:
        s = self.cell
        m = s.model
        sd = self.scratch
        sd.qpos[:] = s.data.qpos
        sd.qvel[:] = 0.0
        q = np.asarray(q_init, dtype=float).copy()

        lo = m.jnt_range[[m.joint(f"j{i + 1}").id for i in range(6)], 0]
        hi = m.jnt_range[[m.joint(f"j{i + 1}").id for i in range(6)], 1]

        pos_err = rot_err = float("inf")
        for _ in range(iters):
            sd.qpos[s.arm_qadr] = q
            mujoco.mj_kinematics(m, sd)
            mujoco.mj_comPos(m, sd)

            cur_pos = sd.site_xpos[s.tcp_site]
            cur_mat = sd.site_xmat[s.tcp_site].reshape(3, 3)
            err = pose_error(cur_pos, cur_mat, target_pos, target_mat)
            pos_err = float(np.linalg.norm(err[:3]))
            rot_err = float(np.linalg.norm(err[3:]))
            if pos_err < pos_tol and (target_mat is None or rot_err < rot_tol):
                break

            jacp, jacr = site_jacobian(m, sd, s.tcp_site)
            if target_mat is None:
                J = jacp[:, s.arm_dof]
                e = err[:3]
            else:
                J = np.vstack([jacp[:, s.arm_dof], jacr[:, s.arm_dof]])
                e = err
            JT = J.T
            dq = JT @ np.linalg.solve(J @ JT + (self.damping**2) * np.eye(J.shape[0]), e)
            norm = np.linalg.norm(dq)
            if norm > step_limit:
                dq *= step_limit / norm
            q = np.clip(q + dq, lo, hi)

        return q, pos_err, rot_err

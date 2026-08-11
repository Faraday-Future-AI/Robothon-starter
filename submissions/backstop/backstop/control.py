"""Operational-space impedance control for the cell's arm.

Same shape as a torque-controlled Cartesian impedance anywhere else: pose error
becomes a wrench, the wrench is clamped, the clamped wrench becomes joint torque
with gravity feed-forward and joint-limit avoidance.

Two details exist specifically because this project is about detecting faults:

  * `tare()` and `contact_force` give a payload-relative wrist reading. The
    monitor watches that signal, so it has to mean "what changed since I picked
    this up" rather than "gravity plus the tool".
  * `saturated` reports when the commanded torque is pinned at a joint's ceiling.
    A degraded joint is invisible in position error alone until it is far too
    late; it shows up here first.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kinematics import pose_error, site_jacobian

#: MuJoCo's force sensor reports the force transmitted from the parent to the
#: sensorised body; we want the force the world applies to the tool, which is the
#: opposite sign. Asserted in tests/test_cell.py::test_force_sign.
FORCE_SIGN = -1.0


@dataclass
class Gains:
    kp_pos: np.ndarray = field(default_factory=lambda: np.array([2200.0, 2200.0, 2200.0]))
    kd_pos: np.ndarray = field(default_factory=lambda: np.array([150.0, 150.0, 150.0]))
    kp_rot: np.ndarray = field(default_factory=lambda: np.array([90.0, 90.0, 90.0]))
    kd_rot: np.ndarray = field(default_factory=lambda: np.array([10.0, 10.0, 10.0]))
    ki_pos: np.ndarray = field(default_factory=lambda: np.array([1200.0, 1200.0, 1200.0]))
    i_clamp: float = 0.010
    max_force: float = 60.0
    max_torque: float = 18.0
    contact_cap: float = 35.0
    admittance: float = 0.0014
    admittance_relax: float = 2.0
    max_yield: float = 0.035
    limit_margin: float = 0.12
    limit_kp: float = 50.0


class ArmController:
    def __init__(self, cell, gains: Gains | None = None):
        self.cell = cell
        self.gains = gains or Gains()
        self.dt = float(cell.model.opt.timestep)
        m = cell.model
        self._lo = np.array([m.jnt_range[m.joint(f"j{i+1}").id, 0] for i in range(6)])
        self._hi = np.array([m.jnt_range[m.joint(f"j{i+1}").id, 1] for i in range(6)])

        self.force_bias = np.zeros(3)
        self.yield_offset = np.zeros(3)
        self._i_pos = np.zeros(3)

        self.last_wrench = np.zeros(6)
        self.last_clamped = False
        self.last_yielding = False
        self.last_saturated = np.zeros(6, dtype=bool)
        self.last_tau = np.zeros(6)

    # ------------------------------------------------------------------ forces

    def tare(self) -> None:
        """Zero the wrist against the current load, payload included."""
        self.force_bias = self.cell.wrist_force.copy()

    @property
    def contact_force(self) -> np.ndarray:
        c = self.cell
        local = FORCE_SIGN * (c.wrist_force - self.force_bias)
        return c.data.site_xmat[c.ft_site].reshape(3, 3) @ local

    @property
    def contact_magnitude(self) -> float:
        return float(np.linalg.norm(self.contact_force))

    @property
    def saturated(self) -> np.ndarray:
        """Which joints are pinned at their commanded-torque ceiling."""
        return self.last_saturated.copy()

    # ----------------------------------------------------------------- command

    def hold(
        self,
        target_pos: np.ndarray,
        target_mat: np.ndarray | None = None,
        contact_cap: float | None = None,
        posture: np.ndarray | None = None,
        rot_scale: float = 1.0,
        yield_enabled: bool = True,
    ) -> np.ndarray:
        c, g = self.cell, self.gains
        m, d = c.model, c.data
        cap = g.contact_cap if contact_cap is None else contact_cap

        f_contact = self.contact_force
        mag = float(np.linalg.norm(f_contact))
        self.last_yielding = False
        if yield_enabled and mag > cap:
            self.yield_offset += self.dt * g.admittance * (mag - cap) * f_contact / (mag + 1e-9)
            self.last_yielding = True
        else:
            self.yield_offset *= max(0.0, 1.0 - self.dt * g.admittance_relax)
        norm = float(np.linalg.norm(self.yield_offset))
        if norm > g.max_yield:
            self.yield_offset *= g.max_yield / norm

        err = pose_error(c.tcp_pos, c.tcp_mat, np.asarray(target_pos) + self.yield_offset, target_mat)
        jacp, jacr = site_jacobian(m, d, c.tcp_site)
        Jp, Jr = jacp[:, c.arm_dof], jacr[:, c.arm_dof]
        qd = c.arm_qd

        force = g.kp_pos * err[:3] + g.ki_pos * self._i_pos - g.kd_pos * (Jp @ qd)
        torque = (
            rot_scale * (g.kp_rot * err[3:] - g.kd_rot * (Jr @ qd))
            if target_mat is not None else np.zeros(3)
        )

        self.last_clamped = False
        fn = float(np.linalg.norm(force))
        if fn > g.max_force:
            force *= g.max_force / fn
            self.last_clamped = True
        tn = float(np.linalg.norm(torque))
        if tn > g.max_torque:
            torque *= g.max_torque / tn
        self.last_wrench = np.concatenate([force, torque])

        # Integrate only out of contact: touch pads, not force magnitude, because
        # a carried payload biases the magnitude but not the pads.
        if not self.last_clamped and not self.last_yielding and float(np.max(c.touch)) < 0.5:
            self._i_pos = np.clip(self._i_pos + err[:3] * self.dt, -g.i_clamp, g.i_clamp)

        if target_mat is not None:
            J = np.vstack([Jp, Jr])
            tau = J.T @ np.concatenate([force, torque])
        else:
            J = Jp
            tau = Jp.T @ force
        tau = tau + d.qfrc_bias[c.arm_dof]

        if posture is not None:
            tau_post = 14.0 * (np.asarray(posture) - c.arm_q) - 3.0 * qd
            J_pinv = np.linalg.pinv(J, rcond=1e-4)
            tau = tau + (np.eye(6) - J_pinv @ J).T @ tau_post

        q = c.arm_q
        tau = tau + g.limit_kp * (
            np.maximum(0.0, (self._lo + g.limit_margin) - q)
            - np.maximum(0.0, q - (self._hi - g.limit_margin))
        )

        # The ctrlrange is what a degraded joint actually loses, so the clip has to
        # read it live rather than cache it at construction time.
        lo = m.actuator_ctrlrange[c.arm_act, 0]
        hi = m.actuator_ctrlrange[c.arm_act, 1]
        clipped = np.clip(tau, lo, hi)
        self.last_saturated = np.abs(clipped - tau) > 1e-6
        self.last_tau = clipped
        d.ctrl[c.arm_act] = clipped
        return clipped

    def grip(self, force: float) -> None:
        c = self.cell
        lo, hi = c.model.actuator_ctrlrange[c.grip_act]
        c.data.ctrl[c.grip_act] = float(np.clip(force, lo, hi))

    def reset(self) -> None:
        self.yield_offset[:] = 0.0
        self._i_pos[:] = 0.0

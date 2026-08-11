"""Station keeping: thruster allocation for the floating base.

The vehicle is held on a 6-DOF setpoint by a PD law whose output is a wrench,
which is then distributed across eight thrusters by pseudo-inverse of the
allocation matrix. The allocation matrix is *read out of the model* — each
thruster's mount position and axis come from its site — so moving a thruster in
the MJCF changes the mixing automatically instead of silently invalidating a
hand-written table.

Two deliberate limitations, because they are what make the task hard and honest:

  * each thruster saturates at its ctrlrange, so a strong gust or a hard pull on
    the arm is NOT fully rejected — the residual is visible in telemetry
  * the thrusters have a 120 ms first-order lag (declared in the MJCF), so the
    station-keeper is always a little behind the disturbance

Which is the whole point: the base moves millimetres while the tool is in
contact, and a pilot 2 s away cannot correct for that. The local loop can.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

THRUSTERS = ("t_h1", "t_h2", "t_h3", "t_h4", "t_v1", "t_v2", "t_v3", "t_v4")


@dataclass
class StationGains:
    kp_pos: np.ndarray = field(default_factory=lambda: np.array([600.0, 600.0, 700.0]))
    kd_pos: np.ndarray = field(default_factory=lambda: np.array([180.0, 200.0, 220.0]))
    kp_rot: np.ndarray = field(default_factory=lambda: np.array([90.0, 90.0, 90.0]))
    kd_rot: np.ndarray = field(default_factory=lambda: np.array([28.0, 28.0, 28.0]))
    #: Integral action. A current is a near-constant load, and proportional
    #: control against a constant load droops: 25 N of drag over kp=600 parks the
    #: vehicle 42 mm off station and stays there. Real dynamic-positioning
    #: controllers integrate for exactly this reason.
    ki_pos: np.ndarray = field(default_factory=lambda: np.array([260.0, 260.0, 300.0]))
    ki_rot: np.ndarray = field(default_factory=lambda: np.array([40.0, 40.0, 40.0]))
    #: Anti-windup clamps on the accumulated error (m·s and rad·s).
    i_clamp_pos: float = 0.35
    i_clamp_rot: float = 0.25


class StationKeeper:
    """Holds the ROV on a 6-DOF setpoint using the eight thrusters."""

    def __init__(self, scene, gains: StationGains | None = None):
        self.scene = scene
        self.gains = gains or StationGains()
        m = scene.model

        self.act = np.array([m.actuator(n).id for n in THRUSTERS])
        self.ctrl_lo = m.actuator_ctrlrange[self.act, 0].copy()
        self.ctrl_hi = m.actuator_ctrlrange[self.act, 1].copy()

        # ---- allocation matrix, body frame: column i = [axis; r x axis] ----
        # The mount site is looked up through each actuator's transmission target
        # rather than by guessing a site name, so renaming or remounting a
        # thruster in the MJCF can never silently leave a stale mixing table.
        B = np.zeros((6, len(THRUSTERS)))
        for i, act_id in enumerate(self.act):
            site_id = int(m.actuator_trnid[act_id, 0])
            r = m.site_pos[site_id].copy()
            mat = np.zeros(9)
            mujoco.mju_quat2Mat(mat, m.site_quat[site_id])
            axis = mat.reshape(3, 3)[:, 2]  # site transmission acts along local z
            B[0:3, i] = axis
            B[3:6, i] = np.cross(r, axis)
        self.B = B
        self.B_pinv = np.linalg.pinv(B, rcond=1e-6)

        self.setpoint_pos = scene.data.qpos[scene.rov_qadr : scene.rov_qadr + 3].copy()
        self.setpoint_quat = scene.data.qpos[scene.rov_qadr + 3 : scene.rov_qadr + 7].copy()

        self.dt = float(m.opt.timestep)
        self._i_pos = np.zeros(3)
        self._i_rot = np.zeros(3)

        self._vel = np.zeros(6)
        # Telemetry.
        self.last_wrench = np.zeros(6)
        self.last_thrust = np.zeros(len(THRUSTERS))
        self.last_saturated = 0
        self.last_error = np.zeros(3)

    def capture(self) -> None:
        """Take the vehicle's current pose as the setpoint."""
        s = self.scene
        self.setpoint_pos = s.data.qpos[s.rov_qadr : s.rov_qadr + 3].copy()
        self.setpoint_quat = s.data.qpos[s.rov_qadr + 3 : s.rov_qadr + 7].copy()
        self._i_pos[:] = 0.0
        self._i_rot[:] = 0.0

    def nudge(self, delta_pos: np.ndarray) -> None:
        """Move the setpoint (how the pilot repositions the vehicle)."""
        self.setpoint_pos = self.setpoint_pos + np.asarray(delta_pos, dtype=float)

    def command(self) -> np.ndarray:
        s, g = self.scene, self.gains
        m, d = s.model, s.data

        pos = d.qpos[s.rov_qadr : s.rov_qadr + 3]
        quat = d.qpos[s.rov_qadr + 3 : s.rov_qadr + 7]
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, s.rov_body, self._vel, 0)
        omega, vel = self._vel[0:3], self._vel[3:6]

        e_pos = self.setpoint_pos - pos
        self.last_error = e_pos.copy()

        q_err = np.zeros(4)
        q_inv = np.zeros(4)
        mujoco.mju_negQuat(q_inv, quat)
        mujoco.mju_mulQuat(q_err, self.setpoint_quat, q_inv)
        e_rot = np.zeros(3)
        mujoco.mju_quat2Vel(e_rot, q_err, 1.0)

        self._i_pos = np.clip(
            self._i_pos + e_pos * self.dt, -g.i_clamp_pos, g.i_clamp_pos
        )
        self._i_rot = np.clip(
            self._i_rot + e_rot * self.dt, -g.i_clamp_rot, g.i_clamp_rot
        )

        f_world = g.kp_pos * e_pos + g.ki_pos * self._i_pos - g.kd_pos * vel
        m_world = g.kp_rot * e_rot + g.ki_rot * self._i_rot - g.kd_rot * omega

        rot = d.xmat[s.rov_body].reshape(3, 3)
        wrench_body = np.concatenate([rot.T @ f_world, rot.T @ m_world])
        self.last_wrench = wrench_body

        thrust = self.B_pinv @ wrench_body
        clipped = np.clip(thrust, self.ctrl_lo, self.ctrl_hi)
        saturated = np.abs(clipped - thrust) > 1e-6
        self.last_saturated = int(np.sum(saturated))
        # Stop integrating while the thrusters are pinned, or the integrator winds
        # up during a gust it cannot answer and then overshoots when it passes.
        if self.last_saturated:
            self._i_pos = np.clip(self._i_pos - e_pos * self.dt, -g.i_clamp_pos, g.i_clamp_pos)
            self._i_rot = np.clip(self._i_rot - e_rot * self.dt, -g.i_clamp_rot, g.i_clamp_rot)
        self.last_thrust = clipped
        d.ctrl[self.act] = clipped
        return clipped

    @property
    def position_error(self) -> float:
        return float(np.linalg.norm(self.last_error))

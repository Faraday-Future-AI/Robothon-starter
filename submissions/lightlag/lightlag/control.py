"""Operational-space impedance control with real force limiting.

Why torque control and not a position servo: the whole claim of this project is
that the *local* loop can keep contact forces inside a safe envelope while the
human's intent arrives seconds late. A position servo asked to reach a commanded
pose will happily push with whatever force it takes, so "force limited" would be
a label rather than a property. Here the arm is commanded as an impedance:

    1. pose error  →  desired Cartesian wrench (stiffness/damping)
    2. that wrench is CLAMPED to a commanded-force ceiling
    3. an admittance outer loop YIELDS the reference away from anything pressing
       harder than the contact cap, using the wrist F/T sensor
    4. only then is it mapped to joint torques, with buoyancy-corrected
       feed-forward and joint-limit avoidance

Steps 2 and 3 do different jobs and you need both: the clamp bounds what the arm
will *try*, the admittance loop bounds what actually *happens* when the world is
stiffer or closer than expected — which, at 2 s of latency, it regularly is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kinematics import pose_error, site_jacobian

#: The MuJoCo force sensor reports the force transmitted from the parent to the
#: sensorised body. We want the force the WORLD applies to the tool, which is the
#: opposite sign. Verified in tests/test_control.py::test_force_sign by pressing
#: the tool into the panel along +x and asserting the estimate points back at -x.
FORCE_SIGN = -1.0


@dataclass
class ImpedanceGains:
    """Cartesian stiffness/damping and the two force ceilings."""

    kp_pos: np.ndarray = field(default_factory=lambda: np.array([1500.0, 1500.0, 1500.0]))
    kd_pos: np.ndarray = field(default_factory=lambda: np.array([120.0, 120.0, 120.0]))
    kp_rot: np.ndarray = field(default_factory=lambda: np.array([60.0, 60.0, 60.0]))
    kd_rot: np.ndarray = field(default_factory=lambda: np.array([8.0, 8.0, 8.0]))
    #: Slow integral action on position, FROZEN whenever the wrench is clamped or
    #: the admittance loop is yielding. Free-space accuracy needs it — the current
    #: drags the tool with ~8 N, which against a 1500 N/m stiffness is 5 mm of
    #: droop, and the insertion clearance is 2 mm. Letting it keep integrating in
    #: contact would be the classic mistake: the arm would lean on the bore wall
    #: harder and harder and the force ceiling would become decorative.
    ki_pos: np.ndarray = field(default_factory=lambda: np.array([900.0, 900.0, 900.0]))
    #: Authority given to the integral (m). Has to cover the drag droop in the
    #: strongest current in the randomisation: ~25 N against 1500 N/m is 17 mm.
    i_clamp: float = 0.022
    #: Nullspace posture gains (only bite when the task under-constrains the arm).
    posture_kp: float = 14.0
    posture_kd: float = 3.0
    #: Ceiling on the commanded Cartesian wrench.
    max_force: float = 45.0
    max_torque: float = 14.0
    #: Contact force the admittance loop tries to stay under (N).
    contact_cap: float = 30.0
    #: Yield rate above the cap (m per N per s) and how fast the yield relaxes (1/s).
    admittance: float = 0.0016
    admittance_relax: float = 1.8
    #: Largest total yield offset allowed (m), so a jam cannot walk the arm away.
    max_yield: float = 0.05
    #: Joint-limit avoidance: margin (rad) and stiffness (N·m/rad).
    limit_margin: float = 0.12
    limit_kp: float = 40.0


class ArmController:
    """Impedance controller for the 6-DOF arm plus the coupled gripper."""

    def __init__(self, scene, gains: ImpedanceGains | None = None, hydro=None):
        self.scene = scene
        self.gains = gains or ImpedanceGains()
        self.hydro = hydro
        self.dt = float(scene.model.opt.timestep)

        m = scene.model
        self._lo = np.array([m.jnt_range[m.joint(f"j{i + 1}").id, 0] for i in range(6)])
        self._hi = np.array([m.jnt_range[m.joint(f"j{i + 1}").id, 1] for i in range(6)])
        self._ctrl_lo = m.actuator_ctrlrange[scene.arm_act, 0]
        self._ctrl_hi = m.actuator_ctrlrange[scene.arm_act, 1]

        self.force_bias = np.zeros(3)
        self.torque_bias = np.zeros(3)
        self.yield_offset = np.zeros(3)
        self._i_pos = np.zeros(3)

        # Telemetry for the cockpit.
        self.last_wrench = np.zeros(6)
        self.last_contact_force = np.zeros(3)
        self.last_clamped = False
        self.last_yielding = False

    # ------------------------------------------------------------------ forces

    def tare(self) -> None:
        """Zero the wrist sensor against the current (contact-free) reading.

        Exactly what an ROV pilot does before a contact task: the sensor also sees
        the gripper's own weight and inertia, and we only care about the delta.
        """
        self.force_bias = self.scene.wrist_force.copy()
        self.torque_bias = self.scene.wrist_torque.copy()

    @property
    def contact_force(self) -> np.ndarray:
        """Estimated force the world applies to the tool, world frame (N)."""
        s = self.scene
        local = FORCE_SIGN * (s.wrist_force - self.force_bias)
        mat = s.data.site_xmat[s.ft_site].reshape(3, 3)
        return mat @ local

    @property
    def contact_magnitude(self) -> float:
        return float(np.linalg.norm(self.contact_force))

    # ----------------------------------------------------------------- command

    def hold(
        self,
        target_pos: np.ndarray,
        target_mat: np.ndarray | None = None,
        contact_cap: float | None = None,
        posture: np.ndarray | None = None,
        yield_enabled: bool = True,
        rot_scale: float = 1.0,
    ) -> np.ndarray:
        """Drive the tool toward a pose; returns the joint torques written.

        `rot_scale` softens the angular impedance. Turning it down during an
        insertion is what lets the BORE align the part instead of the wrist
        insisting on its own idea of straight: with full rotational stiffness a
        part whose nose is captured but whose body is a degree off simply levers
        itself against the mouth and stops — which is exactly the 30 mm stall the
        plug used to hit, nose in, shoulders out. Deliberate mechanical compliance
        at the tool is the standard answer to a tight-clearance insertion.
        """
        s, g = self.scene, self.gains
        m, d = s.model, s.data
        cap = g.contact_cap if contact_cap is None else contact_cap

        # ---- 3. admittance: yield away from whatever is pressing too hard ----
        f_contact = self.contact_force
        self.last_contact_force = f_contact
        mag = float(np.linalg.norm(f_contact))
        self.last_yielding = False
        if yield_enabled and mag > cap:
            direction = f_contact / (mag + 1e-9)
            self.yield_offset += self.dt * g.admittance * (mag - cap) * direction
            self.last_yielding = True
        else:
            self.yield_offset *= max(0.0, 1.0 - self.dt * g.admittance_relax)
        norm = float(np.linalg.norm(self.yield_offset))
        if norm > g.max_yield:
            self.yield_offset *= g.max_yield / norm

        # ---- 1. pose error → desired wrench ----
        cur_pos, cur_mat = s.tcp_pos, s.tcp_mat
        err = pose_error(cur_pos, cur_mat, np.asarray(target_pos) + self.yield_offset, target_mat)

        jacp, jacr = site_jacobian(m, d, s.tcp_site)
        Jp = jacp[:, s.arm_dof]
        Jr = jacr[:, s.arm_dof]
        qd = s.arm_qd
        v_lin = Jp @ qd
        v_rot = Jr @ qd

        force = g.kp_pos * err[:3] + g.ki_pos * self._i_pos - g.kd_pos * v_lin
        torque = (
            (rot_scale * g.kp_rot * err[3:] - rot_scale * g.kd_rot * v_rot)
            if target_mat is not None
            else np.zeros(3)
        )

        # ---- 2. clamp what the arm is even allowed to try ----
        self.last_clamped = False
        f_norm = float(np.linalg.norm(force))
        if f_norm > g.max_force:
            force *= g.max_force / f_norm
            self.last_clamped = True

        # Integrate only while genuinely out of contact, so precision in open
        # water never turns into a growing push against something solid.
        #
        # Contact is judged by the TOUCH PADS, not by wrist force magnitude. In a
        # 0.25 m/s current the hydrodynamic load on the tool is ~25 N, so a
        # magnitude test reads "in contact" in open water, freezes the integral,
        # and leaves several millimetres of drag droop uncorrected — which is
        # exactly the error budget a 34 mm stem grasp does not have. Steady drag
        # is a persistent disturbance and cancelling it is precisely the
        # integrator's job.
        touching = float(np.max(self.scene.touch)) > 0.5
        if not self.last_clamped and not self.last_yielding and not touching:
            self._i_pos = np.clip(self._i_pos + err[:3] * self.dt, -g.i_clamp, g.i_clamp)
        t_norm = float(np.linalg.norm(torque))
        if t_norm > g.max_torque:
            torque *= g.max_torque / t_norm
        self.last_wrench = np.concatenate([force, torque])

        # ---- 4. map to joint torques ----
        if target_mat is not None:
            J = np.vstack([Jp, Jr])
            tau = J.T @ np.concatenate([force, torque])
        else:
            J = Jp
            tau = Jp.T @ force

        # Feed-forward: gravity + Coriolis MINUS the buoyancy already acting on
        # the links, otherwise we compensate for weight the water is carrying.
        tau = tau + d.qfrc_bias[s.arm_dof]
        if self.hydro is not None:
            tau -= self.hydro.buoyancy_joint_torque(s.arm_dof)

        # Posture term, projected into the task nullspace. With a 6-DOF task and
        # six joints this is essentially zero; it earns its place for
        # position-only commands, where the wrist is free.
        if posture is not None:
            q = s.arm_q
            tau_post = g.posture_kp * (np.asarray(posture) - q) - g.posture_kd * qd
            J_pinv = np.linalg.pinv(J, rcond=1e-4)
            null = np.eye(6) - J_pinv @ J
            tau = tau + null.T @ tau_post

        # Joint-limit avoidance: a soft wall so a Cartesian command that would
        # drive a joint into its stop gets pushed back instead of grinding.
        q = s.arm_q
        over_lo = np.maximum(0.0, (self._lo + g.limit_margin) - q)
        over_hi = np.maximum(0.0, q - (self._hi - g.limit_margin))
        tau = tau + g.limit_kp * (over_lo - over_hi)

        tau = np.clip(tau, self._ctrl_lo, self._ctrl_hi)
        d.ctrl[s.arm_act] = tau
        return tau

    def grip(self, force: float) -> None:
        """Commanded grip force (N). Negative closes, positive opens."""
        s = self.scene
        lo, hi = s.model.actuator_ctrlrange[s.grip_act]
        s.data.ctrl[s.grip_act] = float(np.clip(force, lo, hi))

    def relax_yield(self) -> None:
        """Forget the accumulated admittance offset and integral (between skills)."""
        self.yield_offset[:] = 0.0
        self._i_pos[:] = 0.0

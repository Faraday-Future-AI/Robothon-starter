"""Hydrodynamics: buoyancy, drag and the current disturbance.

MuJoCo has no water, so the wet part of the physics is applied here as external
wrenches every step:

  buoyancy   applied PER BODY across the whole vehicle (hull and every arm link),
             proportional to each body's mass. Lumping the whole subtree's
             buoyancy at the hull's centre of mass would be the easy version and
             would invent a moment that does not exist once the arm reaches out.
  righting   the hull's share acts through a centre of buoyancy ABOVE its centre
             of mass, which is what makes a real ROV self-right in pitch/roll and
             what fights the arm trying to roll the vehicle over.
  drag       diagonal linear + quadratic terms on the hull, computed against the
             *relative* flow, plus a linear term per arm link — sweeping a link
             through water really is damped, and it keeps the contact loop calm.
  current    mean flow plus a slow surge. Subsea current is not constant, and the
             surge is what defeats a feed-forward trim and makes the
             station-keeper earn its place.

Coefficient model, not a validated hull model: the goal is a defensible
disturbance the controller has to reject.

Velocities come from mj_objectVelocity rather than mjData.cvel — cvel is
expressed about the subtree centre of mass, which silently gives the wrong
lever arm if you use it as "the body's world velocity".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np


@dataclass
class Water:
    """Water column parameters for one episode."""

    #: Mean flow in world coordinates (m/s).
    current: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.10, 0.0]))
    #: Amplitude of the slow surge added along the mean flow direction (m/s).
    surge: float = 0.06
    #: Surge period (s) and phase (rad).
    surge_period: float = 11.0
    surge_phase: float = 0.0
    #: Whole-vehicle buoyancy as a fraction of total weight. Just under 1 → very
    #: slightly heavy, the way working ROVs are trimmed so they settle instead of
    #: drifting up.
    rov_buoyancy: float = 0.995
    #: Per-link buoyancy as a fraction of that link's weight. The arm is dense
    #: metal (MJCF density 1200 kg/m³) displacing water at 1000, so a link keeps
    #: ~17% of its dry weight underwater. This is NOT the same number as the
    #: vehicle trim: the hull's float block carries the remainder. Getting this
    #: wrong by lumping one ratio over the whole subtree invents a moment as soon
    #: as the arm reaches out, and leaves the controller's gravity compensation
    #: off by tens of newtons.
    link_buoyancy: float = 1000.0 / 1200.0
    #: Spare plug trim. Keeping it in the basket is the BACKSTOPS' job, not this
    #: number's: making the plug heavy enough that friction alone resists the
    #: current (0.60) also makes it sag ~4 N in a compliant grasp, and a payload
    #: that hangs is a payload that will not enter a 2 mm clearance.
    plug_buoyancy: float = 0.85
    #: Centre of buoyancy offset from the hull origin, body frame (m).
    cob_offset: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.08]))
    #: Hull translational drag, body frame: linear (N·s/m), quadratic (N·s²/m²).
    hull_drag_lin: np.ndarray = field(default_factory=lambda: np.array([60.0, 95.0, 105.0]))
    hull_drag_quad: np.ndarray = field(default_factory=lambda: np.array([180.0, 270.0, 310.0]))
    #: Hull rotational drag (N·m·s/rad).
    hull_drag_ang: np.ndarray = field(default_factory=lambda: np.array([9.0, 11.0, 11.0]))
    #: Linear drag on each arm link (N·s/m).
    link_drag_lin: float = 14.0
    #: Plug drag — enough that a dropped plug sinks slowly rather than like a rock.
    plug_drag_lin: float = 3.5
    plug_drag_quad: float = 9.0

    def flow(self, t: float) -> np.ndarray:
        """Instantaneous flow velocity in world coordinates."""
        speed = float(np.linalg.norm(self.current))
        if speed < 1e-9:
            return self.current.copy()
        direction = self.current / speed
        phase = 2.0 * np.pi * t / self.surge_period + self.surge_phase
        return self.current + direction * self.surge * np.sin(phase)


class Hydrodynamics:
    """Applies `Water` to a `Scene`, once per physics step."""

    def __init__(self, scene, water: Water | None = None):
        self.scene = scene
        self.water = water or Water()
        m = scene.model
        self.hull = scene.rov_body
        self.plug = scene.spare_body
        self.gravity = m.opt.gravity.copy()

        # Bodies making up the vehicle: hull + every arm link below it.
        self.vehicle: list[int] = []
        for b in range(m.nbody):
            parent = b
            while parent != 0:
                if parent == self.hull:
                    self.vehicle.append(b)
                    break
                parent = m.body_parentid[parent]
        self.vehicle_mass = np.array([float(m.body_mass[b]) for b in self.vehicle])
        self.links = [b for b in self.vehicle if b != self.hull]
        self.link_mass = {b: float(m.body_mass[b]) for b in self.links}
        self.plug_mass = float(m.body_subtreemass[self.plug])

        # Hull buoyancy takes up whatever the links do not carry, so that the
        # VEHICLE ends up at the requested trim while each link keeps its own
        # physically correct share.
        total = float(self.vehicle_mass.sum())
        link_share = sum(self.link_mass.values()) * self.water.link_buoyancy
        hull_mass = float(m.body_mass[self.hull])
        self.hull_buoy_ratio = (total * self.water.rov_buoyancy - link_share) / max(hull_mass, 1e-9)

        self._vel = np.zeros(6)
        self._jac = np.zeros((3, m.nv))
        #: Per-body buoyant force, world frame. The arm controller subtracts the
        #: joint-space projection of this from qfrc_bias, otherwise it would
        #: compensate for gravity that buoyancy has already cancelled.
        self.buoy_force: dict[int, np.ndarray] = {}
        # Telemetry.
        self.last_flow = np.zeros(3)
        self.last_hull_drag = np.zeros(3)

    def _world_velocity(self, body: int) -> np.ndarray:
        """[angular(3), linear(3)] of the body frame origin, world coordinates."""
        mujoco.mj_objectVelocity(
            self.scene.model, self.scene.data, mujoco.mjtObj.mjOBJ_BODY, body, self._vel, 0
        )
        return self._vel

    def apply(self) -> None:
        d = self.scene.data
        w = self.water
        flow = w.flow(d.time)
        self.last_flow = flow
        d.xfrc_applied[:] = 0.0

        # ---- buoyancy, per body ----
        for body in self.links:
            f = -self.gravity * self.link_mass[body] * w.link_buoyancy
            d.xfrc_applied[body, 0:3] = f
            self.buoy_force[body] = f
        f_hull_buoy = (
            -self.gravity * float(self.scene.model.body_mass[self.hull]) * self.hull_buoy_ratio
        )
        d.xfrc_applied[self.hull, 0:3] = f_hull_buoy
        self.buoy_force[self.hull] = f_hull_buoy

        # ---- hull: righting moment + 6-DOF drag ----
        hull_mat = d.xmat[self.hull].reshape(3, 3)
        vel = self._world_velocity(self.hull)
        omega, v_world = vel[0:3].copy(), vel[3:6].copy()

        v_body = hull_mat.T @ (v_world - flow)
        f_drag = hull_mat @ -(w.hull_drag_lin * v_body + w.hull_drag_quad * np.abs(v_body) * v_body)

        w_body = hull_mat.T @ omega
        m_drag = hull_mat @ -(
            w.hull_drag_ang * w_body + 0.5 * w.hull_drag_ang * np.abs(w_body) * w_body
        )

        # The hull's buoyant force acts at the centre of buoyancy, not the centre
        # of mass, so express the offset as an explicit righting moment.
        m_right = np.cross(hull_mat @ w.cob_offset, f_hull_buoy)

        d.xfrc_applied[self.hull, 0:3] += f_drag
        d.xfrc_applied[self.hull, 3:6] += m_right + m_drag
        self.last_hull_drag = f_drag

        # ---- arm links: linear drag against the flow ----
        for body in self.links:
            v_link = self._world_velocity(body)[3:6] - flow
            d.xfrc_applied[body, 0:3] += -w.link_drag_lin * v_link

        # ---- loose plug ----
        v_plug = self._world_velocity(self.plug)[3:6] - flow
        f_plug = -(w.plug_drag_lin * v_plug + w.plug_drag_quad * np.abs(v_plug) * v_plug)
        d.xfrc_applied[self.plug, 0:3] = (
            -self.gravity * self.plug_mass * w.plug_buoyancy + f_plug
        )

    def buoyancy_joint_torque(self, dof_ids: np.ndarray) -> np.ndarray:
        """Joint-space torque the buoyant forces produce on `dof_ids`.

        The arm controller subtracts this from qfrc_bias. Without it the
        feed-forward term compensates for gravity that buoyancy already cancelled,
        and the arm creeps upward with tens of newtons of phantom lift.

        Only the links matter here: the hull sits above every arm joint in the
        tree, so its buoyancy contributes nothing to arm-joint torque.
        """
        m, d = self.scene.model, self.scene.data
        tau = np.zeros(m.nv)
        for body in self.links:
            f = self.buoy_force.get(body)
            if f is None:
                continue
            mujoco.mj_jacBodyCom(m, d, self._jac, None, body)
            tau += self._jac.T @ f
        return tau[dof_ids]

"""Model loading and named-index bookkeeping for the subsea scene.

Every other module talks to the simulation through `Scene`, so the mapping from
names in the MJCF to raw MuJoCo indices lives in exactly one place. Nothing here
implements policy; it is the sensor/actuator plumbing plus the handful of
privileged readouts that scoring (never control) is allowed to use.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import mujoco
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_XML = os.path.normpath(os.path.join(_HERE, os.pardir, "assets", "subsea_panel.xml"))

ARM_JOINTS = ("j1", "j2", "j3", "j4", "j5", "j6")
ARM_ACTUATORS = ("a_j1", "a_j2", "a_j3", "a_j4", "a_j5", "a_j6")
SLOTS = ("a", "b", "c")

#: Finger joint value that just closes on a given diameter. The pads sit 7 mm
#: inboard of the finger body origin, which starts 30 mm off centre, so the clear
#: gap between pads is 2*(0.023 + q).
def grip_q_for_diameter(diameter: float) -> float:
    return diameter / 2.0 - 0.023


@dataclass(frozen=True)
class Limits:
    """Physical limits the task is scored against (see README)."""

    #: Contact force above this on any task hardware counts as a damage event.
    #: A property of the modelled hardware — a wet-mate connector flange takes
    #: this much side load — deliberately set well above the arm's 45 N command
    #: clamp so that legitimate transients (a part reaching a mechanical stop,
    #: a plug seating) do not read as breakage while a genuine crash, which runs
    #: to several hundred newtons, plainly does.
    damage_force: float = 80.0
    #: The controller's own commanded-wrench ceiling.
    command_force: float = 45.0
    #: Extraction counts as done past this connector travel.
    extracted: float = 0.075
    #: Insertion counts as seated once the plug tip passes this panel-frame x.
    #: Derived from the geometry, not chosen: the spare port's bore spans
    #: x = -0.154 to -0.026 and the plug's barrel is 76 mm long starting 14 mm
    #: behind the tip, so the barrel is entirely inside the bore — fully mated —
    #: once the tip reaches -0.064. The earlier -0.052 was set before the bore was
    #: lengthened and asks for 12 mm of travel beyond full engagement, which is
    #: not "seated", it is "still pushing".
    #: The extra 2 mm is a mating tolerance, the same order as the bore's own
    #: radial clearance and 1.7% of the insertion stroke. Without it the test sits
    #: exactly on the nominal engagement point, and a plug that arrives home and
    #: then relaxes a few tenths of a millimetre as the jaws unload — which is
    #: what the contact model does — reads as not seated at 0.1 mm short.
    seated_x: float = -0.066
    #: ...and the plug axis is within this angle of the socket axis.
    seated_align: float = 0.09  # rad, ~5 deg


class Scene:
    """One loaded copy of the subsea scene, with names resolved to indices."""

    def __init__(self, xml_path: str = DEFAULT_XML):
        self.xml_path = xml_path
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        m = self.model

        self.arm_qadr = np.array([m.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.arm_dof = np.array([m.joint(j).dofadr[0] for j in ARM_JOINTS])
        self.arm_act = np.array([m.actuator(a).id for a in ARM_ACTUATORS])
        self.grip_act = m.actuator("a_grip").id
        self.grip_qadr = m.joint("fl").qposadr[0]

        self.tcp_site = m.site("tcp").id
        self.ft_site = m.site("ft_site").id
        self.rov_body = m.body("rov").id
        self.spare_body = m.body("spare_plug").id
        self.panel_body = m.body("panel").id

        self.rov_qadr = m.joint("rov_free").qposadr[0]
        self.rov_dof = m.joint("rov_free").dofadr[0]
        self.spare_qadr = m.joint("spare_free").qposadr[0]
        self.spare_dof = m.joint("spare_free").dofadr[0]

        self.conn_qadr = {s: m.joint(f"conn_{s}_slide").qposadr[0] for s in SLOTS}
        self.bolt_qadr = {s: m.joint(f"bolt_{s}_slide").qposadr[0] for s in SLOTS}
        self.handle_site = {s: m.site(f"conn_{s}_handle").id for s in SLOTS}
        self.push_site = {s: m.site(f"bolt_{s}_push").id for s in SLOTS}
        self.band_geom = {s: m.geom(f"conn_{s}_band").id for s in SLOTS}
        self.flange_geom = {s: m.geom(f"conn_{s}_flange").id for s in SLOTS}
        self.stem_geom = {s: m.geom(f"conn_{s}_stem").id for s in SLOTS}

        self.mat_corrosion = m.material("mat_corrosion").id
        self.mat_stain = m.material("mat_stain").id
        self.mat_conn = m.material("mat_conn").id

        self.spare_handle_site = m.site("spare_handle").id
        self.spare_tip_site = m.site("spare_tip").id

        self.limits = Limits()

        # Geoms that belong to the manipulator: used to attribute contact forces.
        self._arm_geoms = self._subtree_geoms(m.body("shoulder_yaw").id)
        # Geoms that belong to task hardware, i.e. things we must not break.
        self._hardware_geoms = (
            self._subtree_geoms(self.panel_body)
            | self._subtree_geoms(self.spare_body)
            | {m.geom("bk_deck").id, m.geom("bk_wall_o").id, m.geom("bk_wall_i").id}
        )

        self.home_qpos = m.key("home").qpos.copy()

    # ---------------------------------------------------------------- helpers

    def _subtree_geoms(self, body_id: int) -> set[int]:
        """All geom ids on `body_id` and its descendants."""
        m = self.model
        wanted = {body_id}
        for b in range(m.nbody):
            parent = b
            while parent != 0:
                if parent in wanted:
                    wanted.add(b)
                    break
                parent = m.body_parentid[parent]
        out: set[int] = set()
        for b in wanted:
            start = m.body_geomadr[b]
            out.update(range(start, start + m.body_geomnum[b]))
        return out

    def to_panel_frame(self, world_point: np.ndarray) -> np.ndarray:
        """Express a world point in the panel's frame (plate face sits at x=-0.030)."""
        panel_pos = self.data.xpos[self.panel_body]
        panel_mat = self.data.xmat[self.panel_body].reshape(3, 3)
        return panel_mat.T @ (np.asarray(world_point, dtype=float) - panel_pos)

    # ------------------------------------------------------------- kinematics

    @property
    def tcp_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tcp_site].copy()

    @property
    def tcp_mat(self) -> np.ndarray:
        return self.data.site_xmat[self.tcp_site].reshape(3, 3).copy()

    @property
    def arm_q(self) -> np.ndarray:
        return self.data.qpos[self.arm_qadr].copy()

    @property
    def arm_qd(self) -> np.ndarray:
        return self.data.qvel[self.arm_dof].copy()

    @property
    def grip_q(self) -> float:
        return float(self.data.qpos[self.grip_qadr])

    # ----------------------------------------------------------------- sensors

    def sensor(self, name: str) -> np.ndarray:
        return self.data.sensor(name).data

    @property
    def wrist_force(self) -> np.ndarray:
        """Raw 3-axis wrist force in the sensor frame (N). Needs taring."""
        return self.data.sensor("wrist_force").data.copy()

    @property
    def wrist_torque(self) -> np.ndarray:
        return self.data.sensor("wrist_torque").data.copy()

    @property
    def touch(self) -> np.ndarray:
        """Fingertip normal forces (N), left and right."""
        return np.array(
            [float(self.data.sensor("touch_l").data[0]), float(self.data.sensor("touch_r").data[0])]
        )

    # ------------------------------------------------- privileged task readout
    # Used for scoring and for the synthetic operator's "eyes". Never fed to the
    # autonomy's perception, which has to work off the rendered camera cue.

    def conn_travel(self, slot: str) -> float:
        return float(self.data.qpos[self.conn_qadr[slot]])

    def bolt_travel(self, slot: str) -> float:
        return float(-self.data.qpos[self.bolt_qadr[slot]])

    @property
    def spare_tip(self) -> np.ndarray:
        return self.data.site_xpos[self.spare_tip_site].copy()

    @property
    def spare_axis(self) -> np.ndarray:
        return self.data.sensor("spare_axis").data.copy()

    def contact_force_on_hardware(self) -> float:
        """Largest normal force currently pressing on task hardware (N).

        This is what a damage event is judged on: it looks at every active
        contact where one side is panel/plug/basket hardware, so it catches the
        arm crushing something as well as the plug being jammed into a bore.
        """
        d, m = self.data, self.model
        peak = 0.0
        buf = np.zeros(6)
        for i in range(d.ncon):
            con = d.contact[i]
            if con.geom1 in self._hardware_geoms or con.geom2 in self._hardware_geoms:
                mujoco.mj_contactForce(m, d, i, buf)
                peak = max(peak, abs(float(buf[0])))
        return peak

"""The work cell: model handles, sensor reads, and the few privileged readouts.

Everything else in the package talks to the simulation through `Cell`, so the
name-to-index mapping lives in one place.

The split at the bottom of this file matters more than usual for this project.
`SENSED` values are what the controller and the monitor may use — joint state,
fingertip touch, wrist force. `TRUTH` values are for scoring and for the fault
injector only. A monitor that peeks at TRUTH would be detecting faults by being
told about them, which is exactly the thing this project claims not to do.
"""

from __future__ import annotations

import os

import mujoco
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_XML = os.path.normpath(os.path.join(_HERE, os.pardir, "assets", "cell.xml"))

ARM_JOINTS = ("j1", "j2", "j3", "j4", "j5", "j6")
ARM_ACTUATORS = ("a_j1", "a_j2", "a_j3", "a_j4", "a_j5", "a_j6")
SLOTS = ("a", "b", "c")
N_PARTS = 3

#: Part geometry, in metres. The bore is 26 mm clear against this.
PART_RADIUS = 0.024
PART_HALF_LENGTH = 0.035
#: Contact force above this counts as crushing something. Calibrated against what
#: a NORMAL firm grasp produces: a 22 N squeeze reads ~45 N at a pad once the
#: coupled-finger constraint and the lift's lateral load are included, so a 70 N
#: ceiling flags every successful pick as damage. A real crash — a jaw driven into
#: the fixture, a part rammed into a bore — runs to several hundred.
DAMAGE_FORCE = 120.0


def grip_q_for_diameter(diameter: float) -> float:
    """Finger joint value that just closes on a given diameter.

    Pads sit 8 mm inboard of a finger origin that starts 34 mm off centre, so the
    clear gap between pads is 2 * (0.026 + q).
    """
    return diameter / 2.0 - 0.026


class Cell:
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
        self.ft_site = m.site("ft").id
        self.slot_site = {s: m.site(f"slot_{s}").id for s in SLOTS}

        self.part_body = [m.body(f"part{i}").id for i in range(N_PARTS)]
        self.part_qadr = [m.joint(f"part{i}_free").qposadr[0] for i in range(N_PARTS)]
        self.part_geom = [m.geom(f"part{i}_g").id for i in range(N_PARTS)]
        self.part_top = [m.site(f"part{i}_top").id for i in range(N_PARTS)]
        self.debris_qadr = m.joint("debris_free").qposadr[0]
        self.debris_body = m.body("debris").id

        self.default_friction = m.geom_friction[self.part_geom[0]].copy()
        self.default_ctrlrange = m.actuator_ctrlrange[self.arm_act].copy()

        self.finger_geoms = {
            m.geom(n).id for n in ("fl_prox", "fl_tip", "fr_prox", "fr_tip")
        }
        self.hardware_geoms = self._hardware_geoms()

    def _hardware_geoms(self) -> set[int]:
        m = self.model
        names = ["table", "fx_base", "tray_floor", "debris_g"]
        names += [f"fx_{s}_{t}" for s in SLOTS for t in ("n", "s", "e", "w")]
        names += [f"part{i}_g" for i in range(N_PARTS)]
        return {m.geom(n).id for n in names}

    # ------------------------------------------------------------------ SENSED

    @property
    def arm_q(self) -> np.ndarray:
        return self.data.qpos[self.arm_qadr].copy()

    @property
    def arm_qd(self) -> np.ndarray:
        return self.data.qvel[self.arm_dof].copy()

    @property
    def grip_q(self) -> float:
        return float(self.data.qpos[self.grip_qadr])

    @property
    def tcp_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tcp_site].copy()

    @property
    def tcp_mat(self) -> np.ndarray:
        return self.data.site_xmat[self.tcp_site].reshape(3, 3).copy()

    @property
    def touch(self) -> np.ndarray:
        return np.array(
            [float(self.data.sensor("touch_l").data[0]),
             float(self.data.sensor("touch_r").data[0])]
        )

    @property
    def wrist_force(self) -> np.ndarray:
        return self.data.sensor("wrist_force").data.copy()

    @property
    def arm_torque(self) -> np.ndarray:
        """Torque actually commanded to each arm joint last step."""
        return self.data.ctrl[self.arm_act].copy()

    # ------------------------------------------------------------------- TRUTH
    # Scoring and the fault injector only. Never the monitor.

    def part_pos(self, i: int) -> np.ndarray:
        return self.data.qpos[self.part_qadr[i] : self.part_qadr[i] + 3].copy()

    def part_axis(self, i: int) -> np.ndarray:
        """Part's own long axis in world coordinates."""
        return self.data.xmat[self.part_body[i]].reshape(3, 3)[:, 2].copy()

    def part_upright(self, i: int) -> float:
        return float(abs(self.part_axis(i)[2]))

    def slot_pos(self, s: str) -> np.ndarray:
        return self.data.site_xpos[self.slot_site[s]].copy()

    def part_seated(self, i: int, slot: str, tol_xy: float = 0.018) -> bool:
        """Part standing upright inside a bore, resting on the fixture floor.

        A part at rest has its centre one half-length above that floor, i.e. at
        slot_z + 0.035. The height test allows 10 mm on top of that; asking for
        slot_z + 0.030 asks the part to be 5 mm below the surface it is sitting
        on, which no successful placement can ever satisfy.
        """
        p = self.part_pos(i)
        target = self.slot_pos(slot)
        if np.linalg.norm(p[:2] - target[:2]) > tol_xy:
            return False
        if p[2] > target[2] + PART_HALF_LENGTH + 0.010:
            return False
        return self.part_upright(i) > 0.94

    def which_slot(self, i: int) -> str | None:
        for s in SLOTS:
            if self.part_seated(i, s):
                return s
        return None

    def peak_hardware_contact(self) -> float:
        d, m = self.data, self.model
        peak = 0.0
        buf = np.zeros(6)
        for k in range(d.ncon):
            con = d.contact[k]
            if con.geom1 in self.hardware_geoms or con.geom2 in self.hardware_geoms:
                mujoco.mj_contactForce(m, d, k, buf)
                peak = max(peak, abs(float(buf[0])))
        return peak

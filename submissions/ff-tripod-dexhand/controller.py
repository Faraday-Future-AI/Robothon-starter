"""
Finite-state grasp + in-hand reorientation controller for the FF Tripod Dexterous Hand.

The controller is closed-loop on two signals:
  * fingertip touch sensors  -> drive the "close until force-closure" phase
  * the wrist/object pose     -> sequence descend / lift / reorient / place

It commands MuJoCo `position` actuators (joint-space PD handled by the engine), so the
control law here is a clean state machine over target setpoints rather than low-level torques.
"""
from __future__ import annotations
import numpy as np


# Ordered phases of the manipulation task.
PHASES = ["settle", "reach", "grasp", "lift", "reorient", "place", "release", "done"]


class TripodController:
    def __init__(self, model, data, reorient_angle=2.6):
        self.m, self.d = model, data
        self.reorient_angle = float(reorient_angle)  # target wrist-roll (rad)

        # actuator ids
        A = lambda n: model.actuator(n).id
        self.a_wz, self.a_wr = A("a_wrist_z"), A("a_wrist_roll")
        self.finger_acts = [A(n) for n in
                            ("a_th_mcp", "a_th_pip", "a_f1_mcp", "a_f1_pip", "a_f2_mcp", "a_f2_pip")]
        # touch sensor adr
        self.touch_adr = [model.sensor(n).adr[0] for n in ("th_touch", "f1_touch", "f2_touch")]
        self.objpos_adr = model.sensor("obj_pos").adr[0]

        # setpoints
        self.OPEN = np.array([-0.1, 0.0, -0.1, 0.0, -0.1, 0.0])      # fingers splayed
        self.GRASP_HI = np.array([1.55, 1.45, 1.55, 1.45, 1.55, 1.45])  # max flexion cap
        self.WZ_UP, self.WZ_GRASP, self.WZ_LIFT = 0.05, -0.188, 0.02

        self.phase = "settle"
        self.t0 = 0.0                 # time the current phase started
        self.grip = np.array(self.OPEN, dtype=float)  # current finger setpoint
        self.roll_cmd = 0.0
        self.start_obj_z = None
        self.lift_obj_z = None
        self.metrics = {}

    # --- helpers -------------------------------------------------------------
    def touch(self):
        return np.array([self.d.sensordata[a] for a in self.touch_adr])

    def obj_pos(self):
        a = self.objpos_adr
        return self.d.sensordata[a:a + 3].copy()

    def _enter(self, phase, t):
        self.phase = phase
        self.t0 = t

    # --- main step -----------------------------------------------------------
    def step(self, t):
        """Update actuator targets for the current sim time `t`. Returns the phase name."""
        d = self.d
        dt_phase = t - self.t0
        touch = self.touch()
        n_contact = int((touch > 0.02).sum())

        if self.phase == "settle":
            # let the cube settle and hold hand open & high
            self.grip[:] = self.OPEN
            d.ctrl[self.a_wz] = self.WZ_UP
            d.ctrl[self.a_wr] = 0.0
            if dt_phase > 0.4:
                self.start_obj_z = self.obj_pos()[2]
                self._enter("reach", t)

        elif self.phase == "reach":
            # descend the open hand around the cube
            d.ctrl[self.a_wz] = self.WZ_GRASP
            if dt_phase > 1.2:
                self._enter("grasp", t)

        elif self.phase == "grasp":
            # close fingers progressively until all three pads report contact (force closure)
            if n_contact < 3:
                self.grip = np.minimum(self.grip + 0.012, self.GRASP_HI)
            # once closed, squeeze a touch more for a firm hold, then lift
            firm = (n_contact >= 3) and (touch.min() > 0.05)
            if firm and dt_phase > 0.3:
                self._enter("lift", t)
            if dt_phase > 4.0:  # safety timeout
                self._enter("lift", t)

        elif self.phase == "lift":
            d.ctrl[self.a_wz] = self.WZ_LIFT
            # squeeze toward a firm hold so the wrist roll transfers to the object
            self.grip = np.minimum(self.grip + 0.01, self.GRASP_HI)
            if dt_phase > 1.6:
                self.lift_obj_z = self.obj_pos()[2]
                self._enter("reorient", t)

        elif self.phase == "reorient":
            # keep a firm grip, then roll the wrist slowly so the object tracks it
            self.grip = np.minimum(self.grip + 0.004, self.GRASP_HI)
            target = self.reorient_angle
            self.roll_cmd += np.sign(target - self.roll_cmd) * min(0.005, abs(target - self.roll_cmd))
            d.ctrl[self.a_wr] = self.roll_cmd
            if abs(self.roll_cmd - target) < 0.02 and dt_phase > 1.0:
                self._enter("place", t)
            if dt_phase > 6.0:
                self._enter("place", t)

        elif self.phase == "place":
            d.ctrl[self.a_wz] = self.WZ_GRASP
            if dt_phase > 1.2:
                self._enter("release", t)

        elif self.phase == "release":
            self.grip = np.maximum(self.grip - 0.02, self.OPEN)
            if dt_phase > 0.8:
                d.ctrl[self.a_wz] = self.WZ_UP
                if dt_phase > 1.6:
                    self._enter("done", t)

        # write finger setpoints every step
        for act, val in zip(self.finger_acts, self.grip):
            d.ctrl[act] = val
        if self.phase in ("settle", "reach", "grasp"):
            d.ctrl[self.a_wr] = 0.0
        return self.phase

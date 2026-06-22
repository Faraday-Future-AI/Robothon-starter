"""Closed-loop free-object dexterity skills (the grasp/lift/slip/reorient family).

A wrist-mounted five-finger hand extracts a free part from a socket fixture, lifts it clear,
holds it against gravity, reorients it in-hand, and places it back — all on MEASURED signals
(part qpos + hand<->part contact force). Nothing here ever writes the part's qpos or applies a
force to it: the part is un-actuated and moves only under real fingertip contact.

The lift is a FORM-CLOSURE grasp (the fingers close under the part's cap), so holding does not
depend on a lucky friction value — the grip is robust by construction. The slip-recovery loop
adds margin: if the part lags the hand mid-lift, the fingers ratchet further under the cap.
"""
from __future__ import annotations
import numpy as np
import mujoco
from . import sensors as S
from .control import Controller

GRASP_CLOSE_FLEX = 1.22                    # validated closure: fingers seat under the cap
GRASP_THUMB = 1.30
RATCHET_CAP = 1.42                          # slip-recovery never over-curls past this
LIFT_H = 0.095                             # wrist travel that clears the socket rim


class GraspController(Controller):
    """Controller + the wrist carriage + free-object grasp skills."""

    def __init__(self, model, data, info=None):
        super().__init__(model, data, info)
        self.wl_act = self.act.get("wrist_lift_a")
        self.wr_act = self.act.get("wrist_roll_a")
        self.part_g = S.part_geom_ids(model)
        self.hand_g = S.hand_geom_ids(model)
        self.oz = S.jadr(model, "obj_free")[0] + 2          # part free-joint z qpos address
        self.oqs = S.jadr(model, "obj_free")[0]             # part free-joint qpos start
        self.wl_q = S.jadr(model, "wrist_lift")[0]
        self.wr_q = S.jadr(model, "wrist_roll")[0]
        self._flex = 0.05

    # --- wrist + readers --------------------------------------------------------------
    def wrist(self, lift, roll=0.0):
        if self.wl_act is not None:
            self.d.ctrl[self.wl_act] = lift
        if self.wr_act is not None:
            self.d.ctrl[self.wr_act] = roll
        return self

    def part_z(self):
        return float(self.d.qpos[self.oz])

    def part_quat(self):
        return self.d.qpos[self.oqs + 3:self.oqs + 7].copy()

    def wrist_lift_q(self):
        return float(self.d.qpos[self.wl_q])

    def grip_force(self):
        return S.grip_force_on_part(self.m, self.d, self.part_g, self.hand_g)

    def cone_margin(self):
        return S.friction_cone_margins(self.m, self.d, self.part_g, self.hand_g)

    def _drive_grip(self, flex, roll=0.0, lift=0.0):
        self.drive(flex, thumb=float(np.clip(flex + 0.08, 0.3, GRASP_THUMB)))
        self.wrist(lift, roll)

    # --- skills -----------------------------------------------------------------------
    def settle_open(self, n=200):
        for _ in range(n):
            self.drive(0.05, contact=False); self.wrist(0.0); self.step(1)
        return self

    def approach_and_grasp(self, close_flex=GRASP_CLOSE_FLEX, steps=460):
        """Close the fingers around the part's neck, under the cap. Closed in a measured ramp
        so the grip seats; returns the achieved grip force + contact count."""
        z0 = self.part_z()
        for i in range(steps):
            flex = 0.45 + (close_flex - 0.45) * min(1.0, i / (0.66 * steps))
            self._drive_grip(flex, lift=0.0); self.step(1)
        self._flex = close_flex
        gf = self.grip_force()
        return {"grip_force_N": gf, "rest_z": z0, "seated": gf > 0.2}

    def extract_lift(self, height=LIFT_H, steps=900, adaptive=True, ramp=600,
                     grip_floor=4.5):
        """Raise the wrist to lift the part clear of the socket.

        `adaptive=True` (the skill): the fingers ratchet tighter — bounded, never over-curling —
        whenever the part lags the commanded hand height (slip) OR the measured grip force drops
        below `grip_floor`, so the part is pinched steadily. `adaptive=False` (the open-loop
        ablation baseline): a FIXED grip, no feedback — a heavy/low-friction part then slips out.
        Returns rise, held flag, min grip, #tightenings (a direct count of recovery events)."""
        z0 = self.part_z()
        flex = self._flex
        tighten = 0
        min_grip = 1e9
        for i in range(steps):
            lift = height * min(1.0, i / ramp)
            slip = self.wrist_lift_q() - (self.part_z() - z0)     # hand up, part not -> slipping
            if adaptive and (slip > 0.007 or self.grip_force() < grip_floor) and flex < RATCHET_CAP:
                flex = min(flex + 0.0035, RATCHET_CAP); tighten += 1
            self._drive_grip(flex, lift=lift); self.step(1)
            if i > ramp * 0.5:
                min_grip = min(min_grip, self.grip_force())
        self._flex = flex
        rise = self.part_z() - z0
        return {"rise_m": rise, "held": rise > 0.05, "tightenings": tighten,
                "min_grip_N": 0.0 if min_grip > 1e8 else min_grip, "lift_target_m": height}

    def hold(self, steps=400):
        """Hold the lifted part; report vertical drift (a real grasp holds steady)."""
        z0 = self.part_z()
        worst = 0.0
        for _ in range(steps):
            self._drive_grip(self._flex, lift=LIFT_H); self.step(1)
            worst = max(worst, abs(self.part_z() - z0))
        return {"hold_drift_m": worst, "held_z": self.part_z()}

    def reorient(self, angle_rad, steps=500):
        """Roll the held part about the approach axis by commanding the wrist roll while the
        grip holds. The part follows the hand -> in-hand reorientation. Returns the achieved
        part-roll (from its quaternion) vs the commanded angle."""
        q0 = self.part_quat()
        for i in range(steps):
            roll = angle_rad * min(1.0, i / (0.7 * steps))
            self._drive_grip(self._flex, lift=LIFT_H, roll=roll); self.step(1)
        q1 = self.part_quat()
        achieved = _quat_roll_delta(q0, q1)
        return {"commanded_deg": float(np.degrees(angle_rad)),
                "achieved_deg": float(np.degrees(achieved)),
                "still_held": self.grip_force() > 0.1}

    def release_drop_test(self, steps=260):
        """Honesty: with the part lifted, OPEN the hand. An un-actuated part held only by
        contact MUST fall. A scripted/teleported 'grasp' would not."""
        z0 = self.part_z()
        for _ in range(steps):
            self.drive(0.05, contact=False); self.wrist(LIFT_H); self.step(1)
        return {"dropped_m": z0 - self.part_z(), "fell": (z0 - self.part_z()) > 0.04}

    def place_back(self, steps=700):
        """Lower the part back toward the socket and release; report it returns to rest."""
        for i in range(steps):
            lift = LIFT_H * (1.0 - min(1.0, i / (0.7 * steps)))
            self._drive_grip(self._flex, lift=lift); self.step(1)
        for _ in range(160):
            self.drive(0.05, contact=False); self.wrist(0.0); self.step(1)
        return {"placed_z": self.part_z()}


def _quat_roll_delta(q0, q1):
    """Signed rotation angle (rad) of q1 relative to q0 about their relative axis."""
    def norm(q):
        n = np.linalg.norm(q); return q / n if n > 0 else q
    q0 = norm(np.asarray(q0, float)); q1 = norm(np.asarray(q1, float))
    # relative quaternion q_rel = q1 * conj(q0)
    w0, x0, y0, z0 = q0
    w1, x1, y1, z1 = q1
    cw = w1 * w0 + x1 * x0 + y1 * y0 + z1 * z0          # dot = cos(theta/2)
    cw = float(np.clip(abs(cw), 0.0, 1.0))
    return 2.0 * np.arccos(cw)

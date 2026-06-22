"""Cooperative control for the two-robot DUET bench.

Each arm runs its OWN force loop (advance the shoulder until its measured pad force hits a
target). The two loops are coupled only through the shared beam, yet converge together. On
top of the per-arm loops, the coordinator expresses cooperation in measured terms:
  - share(total, ratio)      : split a total load between the robots to a commanded ratio
  - handoff(total, a->b)     : pass the load from one robot to the other, beam held
  - hold_level(...) / tilt   : drive the beam via the force DIFFERENCE
  - reject_disturbance(...)  : both arms respond to an external beam torque
No task DOF is actuated; the beam moves only under the arms' contact forces.
"""
from __future__ import annotations
import numpy as np
import mujoco
from . import sensors as S, bench as B

PRESS_SIGN = B.PRESS_SIGN
KF = 0.015                 # per-arm force-loop gain
SH_MAX = 1.3               # press magnitude clamp


def minjerk(u):
    """Quintic minimum-jerk time-scaling s(u) = 10u^3 - 15u^4 + 6u^5, u in [0,1].
    Zero velocity/acceleration at the endpoints -> smooth cooperative force transitions."""
    u = min(1.0, max(0.0, u))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


class DuetController:
    def __init__(self, model, data, info):
        self.m = model
        self.d = data
        self.info = info
        self.act = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a): a
                    for a in range(model.nu)}
        self.sh = {"L": 0.2, "R": 0.2}      # press magnitudes
        _, self.beam_dof = S.beam_adr(model)

    # --- low level --------------------------------------------------------------------
    def _apply(self):
        for side in B.SIDES:
            self.d.ctrl[self.act[self.info[side]["shoulder"] + "_a"]] = self.sh[side] * PRESS_SIGN[side]
            self.d.ctrl[self.act[self.info[side]["elbow"] + "_a"]] = 0.0

    def step(self, n=1):
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)
        return self

    def force(self, side):
        return S.arm_force(self.m, self.d, self.info, side)

    def beam_deg(self):
        return S.beam_deg(self.m, self.d)

    def reset(self):
        mujoco.mj_resetData(self.m, self.d)
        self.sh = {"L": 0.2, "R": 0.2}
        return self

    # --- core: drive each arm's force toward its target -------------------------------
    def coregulate(self, FL_t, FR_t, steps=700, record=None, noise_std=0.0, noise_seed=0):
        """Each arm independently force-regulates to its own target on the shared beam.
        `noise_std` injects seeded Gaussian noise into the FED-BACK force reading only (never
        the physics) -> tests graceful degradation; the returned forces are the TRUE values."""
        rng = np.random.default_rng(noise_seed) if noise_std > 0 else None
        for t in range(steps):
            for side, tgt in (("L", FL_t), ("R", FR_t)):
                sensed = self.force(side) + (rng.normal(0.0, noise_std) if rng is not None else 0.0)
                err = tgt - sensed
                self.sh[side] = float(np.clip(self.sh[side] + KF * err, 0.0, SH_MAX))
            self._apply()
            self.step(1)
            if record is not None and t % 5 == 0:
                record.append((t * self.m.opt.timestep, self.force("L"), self.force("R"), self.beam_deg()))
        return {"FL": self.force("L"), "FR": self.force("R"), "beam_deg": self.beam_deg()}

    def settle(self, FL_t=4.0, FR_t=4.0, steps=400):
        return self.coregulate(FL_t, FR_t, steps)

    # --- cooperation skills -----------------------------------------------------------
    def share(self, total, ratio, steps=700):
        """Split `total` N between the robots: L gets `ratio`, R gets (1-ratio)."""
        FL_t = total * ratio
        FR_t = total * (1.0 - ratio)
        r = self.coregulate(FL_t, FR_t, steps)
        FL, FR = r["FL"], r["FR"]
        tot = FL + FR
        return {"target_total": total, "target_ratio": ratio,
                "FL": FL, "FR": FR, "total": tot,
                "share_L": FL / (tot + 1e-9), "beam_deg": r["beam_deg"]}

    def handoff(self, total, n_steps=6, settle_steps=300, record=None, smooth=True, coordinated=True):
        """Pass the whole load from L to R in n_steps while holding the beam state.
        `smooth`=True ramps the share via a minimum-jerk profile (zero-jerk endpoints).
        `coordinated`=False is the ablation: L drops without R compensating -> the beam drifts.
        Returns the per-step beam angle (should stay ~constant -> a clean handoff)."""
        self.coregulate(total / 2, total / 2, 500)        # start balanced
        beam0 = self.beam_deg()
        traj = []
        for k in range(n_steps + 1):
            u = k / n_steps
            frac = minjerk(u) if smooth else u            # share of load on R
            FL_t = total * (1.0 - frac)
            FR_t = total * frac if coordinated else total / 2     # uncoordinated: R does not take up
            self.coregulate(FL_t, FR_t, settle_steps, record=record)
            traj.append({"frac_on_R": round(frac, 3), "FL": round(self.force("L"), 3),
                         "FR": round(self.force("R"), 3), "beam_deg": round(self.beam_deg(), 3)})
        beam_drift = max(abs(p["beam_deg"] - beam0) for p in traj)
        return {"total": total, "trajectory": traj, "beam_drift_deg": beam_drift,
                "start_beam_deg": beam0, "smooth": smooth, "coordinated": coordinated}

    def slip_recovery(self, total, slip_side="L", steps_hold=300, steps_slip=350, steps_recover=600):
        """Cooperative slip recovery: while sharing `total`, one robot's contact SLIPS (its
        grip is lost). The partner must take up the load to hold the beam; then the slipped
        robot RE-ENGAGES and the original even share is restored — closed-loop on measured
        force + beam angle."""
        other = "R" if slip_side == "L" else "L"
        self.coregulate(total / 2, total / 2, steps_hold)
        beam0 = self.beam_deg()
        worst = 0.0
        # --- slip: the slipping arm loses grip (commanded off); partner takes the whole load
        for _ in range(steps_slip):
            self.sh[slip_side] = float(np.clip(self.sh[slip_side] - KF * 3.0 * self.force(slip_side), 0.0, SH_MAX))
            self.sh[other] = float(np.clip(self.sh[other] + KF * (total - self.force(other)), 0.0, SH_MAX))
            self._apply(); self.step(1)
            worst = max(worst, abs(self.beam_deg() - beam0))
        partner_force = self.force(other)
        slipped_force = self.force(slip_side)
        # --- recovery: re-engage the slipped arm, restore the even share
        for _ in range(steps_recover):
            for side in (slip_side, other):
                self.sh[side] = float(np.clip(self.sh[side] + KF * (total / 2 - self.force(side)), 0.0, SH_MAX))
            self._apply(); self.step(1)
            worst = max(worst, abs(self.beam_deg() - beam0))
        FL, FR = self.force("L"), self.force("R")
        return {"total": total, "slip_side": slip_side, "max_beam_excursion_deg": worst,
                "partner_force_during_slip": partner_force, "slipped_force_during_slip": slipped_force,
                "recovered_FL": FL, "recovered_FR": FR,
                "recovered_share_err": abs(FL / (FL + FR + 1e-9) - 0.5)}

    def hold_level(self, total, steps=700):
        """Hold the beam level by sharing `total` equally (symmetric -> level)."""
        return self.share(total, 0.5, steps)

    def cooperative_tilt(self, target_deg, base=4.5, steps=1100):
        """Drive the beam to a small target tilt via the force DIFFERENCE (PI on the
        differential) while keeping both arms in contact (internal/shared load ~ base)."""
        gi = 0.0
        lim = base - 0.5
        for _ in range(steps):
            e = target_deg - self.beam_deg()
            gi = float(np.clip(gi + 0.02 * e, -lim, lim))         # integral kills steady-state error
            g = float(np.clip(0.3 * e + gi, -lim, lim))
            FL_t, FR_t = base - g, base + g           # more FR raises beam (+), less FL too
            for side, tgt in (("L", FL_t), ("R", FR_t)):
                self.sh[side] = float(np.clip(self.sh[side] + KF * (tgt - self.force(side)), 0.0, SH_MAX))
            self._apply()
            self.step(1)
        return {"target_deg": target_deg, "beam_deg": self.beam_deg(),
                "error_deg": self.beam_deg() - target_deg,
                "FL": self.force("L"), "FR": self.force("R")}

    def reject_disturbance(self, total, torque, steps=900):
        """Hold the beam level under an external disturbance torque (Nm) on the beam,
        cooperatively re-balancing the two forces. The disturbance is an EXTERNAL wrench,
        not actuation toward the goal."""
        self.hold_level(total, 500)
        base_deg = self.beam_deg()
        beam_bid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "beam")
        worst = 0.0
        for t in range(steps):
            self.d.qfrc_applied[self.beam_dof] = torque       # external disturbance torque
            e = base_deg - self.beam_deg()
            g = float(np.clip(0.3 * e, -(total - 1.0), (total - 1.0)))
            FL_t, FR_t = total / 2 - g, total / 2 + g
            for side, tgt in (("L", FL_t), ("R", FR_t)):
                self.sh[side] = float(np.clip(self.sh[side] + KF * (tgt - self.force(side)), 0.0, SH_MAX))
            self._apply()
            self.step(1)
            worst = max(worst, abs(self.beam_deg() - base_deg))
        self.d.qfrc_applied[self.beam_dof] = 0.0
        return {"torque": torque, "max_excursion_deg": worst,
                "final_deg": self.beam_deg(), "FL": self.force("L"), "FR": self.force("R")}

    def solo_attempt(self, side, target_force, steps=700):
        """One robot alone tries to reach a force the pair would share — used for the
        'two are needed' comparison. The lone arm saturates / over-tilts the beam."""
        other = "R" if side == "L" else "L"
        for _ in range(steps):
            self.sh[side] = float(np.clip(self.sh[side] + KF * (target_force - self.force(side)), 0.0, SH_MAX))
            self.sh[other] = 0.0
            self._apply()
            self.step(1)
        return {"side": side, "target_force": target_force, "reached": self.force(side),
                "beam_deg": self.beam_deg()}

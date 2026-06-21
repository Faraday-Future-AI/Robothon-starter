"""Closed-loop hand skills. Each skill drives only the FINGER servos and feeds back on a
MEASURED signal (mj_contactForce or dial qpos). No skill ever commands a task DOF.

Primitives, all de-risked:
  - regulate_force : advance finger flex under P-feedback until contact force hits a target
  - index_dial     : repeated friction power-strokes until the measured dial angle hits a
                     target (stops within half a stroke quantum for sub-degree precision)
  - hold / stall   : measure setpoint drift; prove the dial stalls when fingers release
"""
from __future__ import annotations
import numpy as np
import mujoco
from . import sensors as S

# stroke envelope (de-risked): rest-on-rim -> deep curl drags the wheel, then lift+return
STROKE_LO, STROKE_HI = 0.55, 1.10
THUMB_HOLD = 0.40


class Controller:
    def __init__(self, model, data, info=None):
        self.m = model
        self.d = data
        self.info = info or {}
        self.act = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a): a
                    for a in range(model.nu)}
        self.tips = S.fingertip_geoms(model)

    # --- low level --------------------------------------------------------------------
    def drive(self, flex, contact=True, thumb=THUMB_HOLD, active=None):
        """Drive finger servos to `flex`. `active` (set of finger names) restricts which
        fingers participate; the rest are held open. None => all fingers."""
        for jn, a in self.act.items():
            if "opp" in jn:
                self.d.ctrl[a] = thumb if (active is None or "thumb" in active) else -0.2
                continue
            finger = jn.split("_")[0]
            if active is not None and finger not in active:
                self.d.ctrl[a] = 0.08
            else:
                self.d.ctrl[a] = flex if contact else 0.08
        return self

    def step(self, n=1):
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)
        return self

    def settle(self, n=200, flex=STROKE_LO, contact=True):
        self.drive(flex, contact)
        self.step(n)
        return self

    def dial_deg(self, joint="dial_j"):
        return np.degrees(S.dial_angle(self.m, self.d, joint))

    def force_on(self, geom_name):
        return S.contact_force_on(self.m, self.d, S.gid(self.m, geom_name))

    # --- skill: contact-force regulation ---------------------------------------------
    def regulate_force(self, geom_name, target_N, max_steps=2500, tol=0.05,
                       k=0.0009, fmin=0.0, fmax=1.55, record=False, active=None,
                       noise_std=0.0, noise_seed=0):
        """P-regulate fingertip flex so contact force on `geom_name` -> target_N.
        Returns measured force, steady RMSE about the target, and the final flex.
        `active` restricts the participating fingers (e.g. a thumb+index pinch).
        `noise_std` adds seeded Gaussian noise to the FED-BACK reading only (never the
        physics) -> tests graceful degradation; the reported RMSE uses the TRUE force."""
        g = S.gid(self.m, geom_name)
        rng = np.random.default_rng(noise_seed)
        flex = STROKE_LO
        hold = []
        trace = []
        stable = 0
        for t in range(max_steps):
            f_true = S.contact_force_on(self.m, self.d, g)
            f_sensed = f_true + (rng.normal(0.0, noise_std) if noise_std > 0 else 0.0)
            err = target_N - f_sensed                         # control acts on the (noisy) sensor
            flex = float(np.clip(flex + k * err, fmin, fmax))
            self.drive(flex, active=active)
            self.step(1)
            if record:
                trace.append((t * self.m.opt.timestep, f_true, flex))
            if abs(target_N - f_true) < tol:                  # convergence judged on TRUE force
                stable += 1
                if t > 300:
                    hold.append(f_true)
            else:
                stable = max(0, stable - 1)
            if stable > 400 and len(hold) > 250:
                break
        hold = np.array(hold[-400:]) if hold else np.array([S.contact_force_on(self.m, self.d, g)])
        rmse = float(np.sqrt(np.mean((hold - target_N) ** 2)))
        per = S.per_finger_force(self.m, self.d, g, self.tips)
        n_contact = sum(1 for v in per.values() if v > 0.15)
        return {"force": float(hold.mean()), "rmse": rmse, "flex": flex,
                "n_contact": n_contact, "per_finger": per, "trace": trace}

    # --- skill: friction dial indexing -----------------------------------------------
    def _power_stroke(self, depth, contact=True, record=None, joint="dial_j", geom="dial_g"):
        hi = STROKE_LO + depth * (STROKE_HI - STROKE_LO)
        gid = S.gid(self.m, geom)
        for i in range(110):                                    # curl down: drag the wheel (linear sweep)
            self.drive(STROKE_LO + (hi - STROKE_LO) * (i / 110), contact)
            self.step(1)
            if record is not None and i % 5 == 0:
                record.append((self.dial_deg(joint), S.contact_force_on(self.m, self.d, gid)))
        for i in range(60):                                     # lift + return: release fast (no back-drag)
            self.drive(0.20 if contact else 0.08, contact)
            self.step(1)

    def index_dial(self, target_deg, tol_deg=0.6, max_strokes=None, joint="dial_j",
                   geom="dial_g", record=False, noise_std=0.0, noise_seed=0):
        """Repeated full-depth friction strokes until the MEASURED dial angle reaches
        target_deg. The drive is one-directional and quantised to ~1.05 deg/stroke, so we
        stop within half a stroke of the goal (closed-loop on qpos, never on a clock).
        `noise_std` corrupts the fed-back ANGLE only (the error is judged TRUE)."""
        self.settle(220, STROKE_LO)
        start = self.dial_deg(joint)
        trace = [] if record else None
        rng = np.random.default_rng(noise_seed)
        sign = -1.0                                             # this hand drives angle negative
        if max_strokes is None:
            max_strokes = int(abs(target_deg) / 0.8) + 15
        strokes = 0
        for s in range(max_strokes):
            sensed = abs(self.dial_deg(joint) - start) + (rng.normal(0.0, noise_std) if noise_std > 0 else 0.0)
            if sensed >= abs(target_deg) - tol_deg:             # within half a quantum -> stop
                break
            self._power_stroke(1.0, contact=True, record=trace, joint=joint, geom=geom)
            strokes += 1
        final = self.dial_deg(joint)
        return {"target_deg": sign * abs(target_deg), "final_deg": final - start,
                "error_deg": (final - start) - sign * abs(target_deg),
                "strokes": strokes, "trace": trace or []}

    def index_dial_precise(self, target_deg, model, tol_deg=0.08, aim=0.97, max_fine=16,
                           joint="dial_j", geom="dial_g"):
        """Feed-forward + closed-loop indexing using a fitted `policy.StrokeModel`.

        Coarse phase drives full-depth strokes while a whole stroke still fits under the
        target; the fine phase then places PARTIAL strokes whose depth the model predicts will
        cover the residual. Because the ratchet is one-directional we approach from BELOW (size
        each partial to `aim`x the residual) so we converge without overshoot — reaching
        arc-minute precision while the dial stays un-actuated. ~7x tighter than pure qpos
        closed-loop, using only data the model collected (`policy.calibrate`)."""
        self.settle(220, STROKE_LO)
        start = self.dial_deg()
        full = max(0.3, model.full_stroke_delta())
        strokes = 0
        cap = int(abs(target_deg) / full) + 25
        while abs(self.dial_deg() - start) + full < abs(target_deg) and strokes < cap:
            self._power_stroke(1.0, contact=True, joint=joint, geom=geom)
            strokes += 1
        for _ in range(max_fine):
            resid = abs(target_deg) - abs(self.dial_deg() - start)
            if resid <= tol_deg:
                break
            depth = float(np.clip(model.depth_for(resid * aim), 0.40, 0.82))
            self._power_stroke(depth, contact=True, joint=joint, geom=geom)
            strokes += 1
        final = self.dial_deg()
        return {"target_deg": -abs(target_deg), "final_deg": final - start,
                "error_deg": (final - start) - (-abs(target_deg)),
                "strokes": strokes, "method": "feed_forward+closed_loop"}

    def hold_dial(self, steps=500, joint="dial_j"):
        """Hold the last finger pose; report dial drift over the hold window."""
        a0 = self.dial_deg(joint)
        worst = 0.0
        for _ in range(steps):
            self.drive(STROKE_LO)
            self.step(1)
            worst = max(worst, abs(self.dial_deg(joint) - a0))
        return {"drift_deg": worst, "hold_deg": self.dial_deg(joint)}

    def stall_test(self, n_strokes=8, joint="dial_j", geom="dial_g"):
        """Run the identical stroke MOTION with the hand OPEN (no contact). An un-actuated,
        friction-driven dial must NOT move. A directly-actuated hinge would."""
        a0 = self.dial_deg(joint)
        peakf = 0.0
        for _ in range(n_strokes):
            self._power_stroke(1.0, contact=False, joint=joint, geom=geom)
            peakf = max(peakf, S.contact_force_on(self.m, self.d, S.gid(self.m, geom)))
        return {"moved_deg": abs(self.dial_deg(joint) - a0), "peak_force": peakf}

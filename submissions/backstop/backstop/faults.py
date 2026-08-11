"""Fault injection.

The injector owns a private RNG and writes only to the physics. It never calls
into the controller, the skills or the monitor, and nothing it decides is
readable from any of them — the monitor's inputs are the same sensors whether a
fault was injected or not. That isolation is the whole reason a detection rate
measured here means anything.

Three faults, chosen because each shows up in a different signal:

  slip   the grasped part's friction collapses mid-transfer and it falls out.
         Visible as the fingertip pads unloading and the wrist losing weight.
  jam    debris is parked in the target bore, so the part stops short.
         Visible as axial force rising while depth stops changing.
  fade   one joint's torque ceiling drops, as a failing motor would.
         Visible as that joint's command pinned at its limit while the tool
         falls behind its reference.

Each is a real change to the world, not a flag. A slip really drops the part on
the bench, and getting it back means finding it lying down and grasping it a
different way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FaultRecord:
    kind: str = "none"
    fired_at: float = float("nan")
    phase: str = ""
    detail: str = ""


class FaultInjector:
    """Applies at most one fault per episode, at a phase-dependent moment."""

    def __init__(self, cell, config):
        self.cell = cell
        self.config = config
        self._rng = np.random.default_rng(config.seed * 7919 + 13)
        self.record = FaultRecord(kind=config.fault)
        self._fired = False
        # When during the phase the fault lands, as a fraction of the way in.
        # Early in the phase, so a slip lands while the arm is still traversing.
        # Fired late it arrives once the part is already over its bore and about
        # to descend, where there is no lateral acceleration left to shake it
        # loose — the fault is injected and simply has no effect.
        self._delay = float(self._rng.uniform(0.10, 0.55))
        self._phase_entered: dict[str, float] = {}

    # ------------------------------------------------------------------ helpers

    def _elapsed_in(self, phase: str) -> float:
        t = float(self.cell.data.time)
        self._phase_entered.setdefault(phase, t)
        return t - self._phase_entered[phase]

    # --------------------------------------------------------------------- step

    def step(self, phase: str) -> None:
        cfg = self.config
        if self._fired or cfg.fault == "none":
            return
        c = self.cell
        m = c.model

        if cfg.fault == "slip":
            # Fire partway through a transfer, once the part is genuinely up.
            if phase.startswith("place") and self._elapsed_in(phase) > self._delay:
                i = cfg.fault_part
                if c.part_pos(i)[2] > 0.55:
                    friction = c.default_friction.copy()
                    # 0.10 is not a guess: tools/calibrate_grip.py sweeps grip
                    # force against friction and this is the one value where the
                    # nominal 12 N squeeze reliably drops the part and the 30 N
                    # recovery squeeze reliably holds it, with neither exceeding
                    # the damage ceiling. At 0.06 even 42 N cannot hold it (so no
                    # recovery is possible); at 0.20 even 8 N can (so there is no
                    # fault). Severity moves WHEN it fires, not how slippery.
                    friction[0] = 0.10
                    m.geom_friction[c.part_geom[i]] = friction
                    self._fire(f"part {i} friction -> {friction[0]:.3f}", phase)

        elif cfg.fault == "jam":
            # Park debris in whichever bore the arm is heading for, before it
            # arrives. The part then stops short on a real contact.
            if phase.startswith("place") and self._elapsed_in(phase) > 0.2:
                slot = phase.split(":")[-1] if ":" in phase else "a"
                target = c.slot_pos(slot)
                q = c.debris_qadr
                c.data.qpos[q : q + 3] = target + np.array([0.0, 0.0, 0.022])
                c.data.qpos[q + 3 : q + 7] = np.array([1.0, 0.0, 0.0, 0.0])
                c.data.qvel[c.model.jnt_dofadr[c.model.joint("debris_free").id]:][:6] = 0.0
                self._fire(f"debris parked in slot {slot}", phase)

        elif cfg.fault == "fade":
            # Halve-ish a joint's authority partway through the run.
            if phase.startswith(("pick", "place")) and self._elapsed_in(phase) > self._delay:
                j = cfg.fault_joint
                lo, hi = c.default_ctrlrange[j]
                # 12% of the joint's ceiling. Swept, not guessed: at 0.18 the arm
                # just moves slower and still finishes (a fault with no
                # consequence proves nothing); at 0.07 the joint cannot hold the
                # arm's own weight and it collapses into the bench at 511 N before
                # anything can react. At 0.12 the task becomes genuinely
                # impossible without the arm destroying itself, which is what
                # makes it a clean example of an UNRECOVERABLE fault.
                scale = 0.12 + 0.02 * (1.0 - cfg.severity)
                m.actuator_ctrlrange[c.arm_act[j]] = [lo * scale, hi * scale]
                self._fire(f"joint j{j+1} ceiling -> {hi * scale:.0f} N·m", phase)

    def _fire(self, detail: str, phase: str) -> None:
        self._fired = True
        self.record.fired_at = float(self.cell.data.time)
        self.record.phase = phase
        self.record.detail = detail

    @property
    def fired(self) -> bool:
        return self._fired

#!/usr/bin/env python3
"""Measure where the gripper actually loses a part.

    python tools/calibrate_grip.py

Sweeps squeeze force against part friction and reports, for each pair, whether a
picked part survives a transfer. The slip fault's friction and the recovery's
squeeze are both read off this table rather than estimated: a capacity computed
from mu*N*2 is off by enough that the "recovery" either drops the part again or
crushes it.
"""
from __future__ import annotations
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backstop.task import Episode, EpisodeConfig            # noqa: E402
from backstop.skills import Skills, run, tool_down, TRAVERSE_Z  # noqa: E402
from backstop.cell import DAMAGE_FORCE                      # noqa: E402

GRIPS = (-8, -12, -16, -22, -30, -42)
FRICTIONS = (0.02, 0.04, 0.06, 0.10, 0.20, 0.80)

def main() -> int:
    ep = Episode()
    print(f"{'grip N':>7} | " + " ".join(f"{f:>7}" for f in FRICTIONS))
    print("-" * (9 + 8 * len(FRICTIONS)))
    for grip in GRIPS:
        cells = []
        for fr in FRICTIONS:
            ep.reset(EpisodeConfig(seed=1, fault="none"))
            sk = Skills(ep); sk.grip_force = grip
            c = ep.cell
            if not run(ep, sk.pick(1)):
                cells.append("nopick"); continue
            f = c.default_friction.copy(); f[0] = fr
            c.model.geom_friction[c.part_geom[1]] = f
            run(ep, sk.move_to(np.array([0.42, 0.16, TRAVERSE_Z]), tool_down(),
                               speed=0.28, tol=0.01, grip=grip, timeout=8.0))
            held = c.part_pos(1)[2] > 0.60
            crush = ep.metrics.peak_contact > DAMAGE_FORCE
            cells.append(("HOLD" if held else "drop") + ("!" if crush else ""))
        print(f"{grip:>7} | " + " ".join(f"{v:>7}" for v in cells))
    print("\n!  = peak contact exceeded the damage ceiling")
    print("Pick the fault friction from a column where a low grip drops and a")
    print("moderate grip holds without a '!'.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

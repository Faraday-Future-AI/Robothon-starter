#!/usr/bin/env python
"""Re-runnable honesty audit for DexFab's closed-loop tactile-force claims.

Checks against the LIVE simulation and the source that the grip force is genuinely measured from
mj_contactForce, that the loop genuinely DEPENDS on that sensor (blind it and the grip runs away and
crushes the part), that nothing teleports qpos (the hand is actuated, the part moves only via
dynamics), and that the closed-vs-open ablation is committed with real numbers.

Run:  python audit.py    (exit 0 = all checks pass)
"""
from __future__ import annotations
import os
import re
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dexfab.model import build_model, PRESS_FINGERS          # noqa: E402
from dexfab.control import ForceController                    # noqa: E402
from dexfab.parts import WORKPIECES                           # noqa: E402


def _grip(blind=False, target=3.6, steps=700):
    """Grip the fragile glass vial to a target force; optionally blind the force sensor."""
    m, meta = build_model("glass_lens", (0.0, 0.0, 0.0))
    c = ForceController(m, meta)
    c.reset()
    real = c.force
    if blind:
        c.force = lambda f: 0.0                  # cat cam bien luc -> vong lap mu
    c.regulate(target, steps)
    c.force = real                               # khoi phuc de DO luc that su dat duoc
    peak = max(c.force(f) for f in PRESS_FINGERS)
    return c, peak


def main():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' - ' + detail) if detail else ''}")

    print("DexFab closed-loop honesty audit")
    crush = WORKPIECES["glass_lens"].crush_force

    # 1. Force is genuinely measured from the simulation at the fingertips.
    c, peak_sensored = _grip(blind=False, target=3.6)
    fmean = sum(c.force(f) for f in PRESS_FINGERS) / len(PRESS_FINGERS)
    check("force is measured live (mj_contactForce > 0 at grip)", fmean > 0.3, f"{fmean:.2f} N")

    # 2. The loop DEPENDS on the sensor: blind it and the grip runs away past the crush limit.
    _, peak_blind = _grip(blind=True, target=3.6)
    check("loop depends on the sensor (blind grip runs away / crushes)",
          peak_blind > crush and peak_sensored < crush,
          f"sensored peak {peak_sensored:.1f} N < {crush:.0f} N crush < blind peak {peak_blind:.1f} N")

    # 3. No qpos teleport: the live sim is driven through d.ctrl / xfrc_applied; the part moves only via dynamics.
    src = open(os.path.join(HERE, "dexfab", "control.py"), encoding="utf-8").read()
    suspects = [ln for ln in src.splitlines() if re.search(r'self\.d\.qpos\s*\[.*\]\s*=', ln)]
    check("no qpos teleport in the controller (only ctrl + external force)", len(suspects) == 0,
          f"{len(suspects)} suspect write(s)")

    # 4. The closed-vs-open ablation is committed with real numbers, and closed is genuinely safer.
    ap = os.path.join(HERE, "results", "ablation.json")
    abl = json.load(open(ap, encoding="utf-8")) if os.path.exists(ap) else {}
    check("ablation.json committed (closed vs open-loop crush-avoidance)",
          os.path.exists(ap) and "closed_loop_crush_avoid" in abl and abl.get("trials", 0) >= 5,
          f"{abl.get('trials')} trials")
    check("closed-loop genuinely safer than open-loop (measured)",
          abl.get("closed_loop_crush_avoid", 0) > abl.get("open_loop_crush_avoid", 1),
          f"closed {abl.get('closed_loop_crush_avoid')} vs open {abl.get('open_loop_crush_avoid')}")

    print("RESULT:", "ALL CHECKS PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

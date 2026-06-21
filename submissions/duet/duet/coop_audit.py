"""Cooperation verification — proves the two-robot cooperation is genuine and measured
(not one robot doing all the work, not a scripted replay). Machine-checkable, ships in-repo.
"""
from __future__ import annotations
import os
import re
import numpy as np
import mujoco
from . import bench, sensors as S
from .control import DuetController

PKG_DIR = os.path.dirname(os.path.abspath(__file__))


def check_no_actuator_on_beam():
    m, d, info = bench.make_scene()
    bj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "beam_j")
    offenders = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
                 for a in range(m.nu) if int(m.actuator_trnid[a, 0]) == bj]
    return {"check": "no_actuator_on_shared_object", "actuators_on_beam": offenders,
            "passed": len(offenders) == 0,
            "note": "the shared beam moves only under the two robots' contact forces"}


def check_both_contribute():
    """In a balanced hold and an asymmetric share, BOTH robots carry real, nonzero load that
    sums to the commanded total — neither robot is a passenger."""
    m, d, info = bench.make_scene()
    c = DuetController(m, d, info)
    eq = c.hold_level(8.0)
    c.reset()
    asym = c.share(8.0, 0.75)
    both_nonzero = eq["FL"] > 0.5 and eq["FR"] > 0.5 and asym["FL"] > 0.5 and asym["FR"] > 0.5
    sums_ok = abs(eq["total"] - 8.0) < 0.6 and abs(asym["total"] - 8.0) < 0.6
    return {"check": "both_robots_contribute",
            "equal": {"FL": round(eq["FL"], 2), "FR": round(eq["FR"], 2)},
            "asymmetric": {"FL": round(asym["FL"], 2), "FR": round(asym["FR"], 2)},
            "passed": bool(both_nonzero and sums_ok),
            "note": "both robots carry real load that sums to the commanded total"}


def check_handoff_invariance():
    """During a force handoff the load moves fully from one robot to the other while the
    shared beam state stays put — a cooperative invariant a single robot cannot produce."""
    m, d, info = bench.make_scene()
    c = DuetController(m, d, info)
    h = c.handoff(8.0, n_steps=5)
    moved = h["trajectory"][-1]["FR"] > 0.7 * 8.0 and h["trajectory"][0]["FL"] > 0.7 * 8.0
    held = h["beam_drift_deg"] < 1.5
    return {"check": "handoff_invariance", "beam_drift_deg": round(h["beam_drift_deg"], 3),
            "start_FL": h["trajectory"][0]["FL"], "end_FR": h["trajectory"][-1]["FR"],
            "passed": bool(moved and held),
            "note": "the load is handed between robots while the shared object stays put"}


def check_no_time_driven_outputs():
    forbidden = [r"smoothstep", r"\binterp\s*\(\s*t\b", r"\b(?:d|data|self\.d)\.time\b"]
    hits, scanned = [], []
    for fn in sorted(os.listdir(PKG_DIR)):
        if not fn.endswith(".py") or fn == "coop_audit.py":
            continue
        scanned.append(fn)
        with open(os.path.join(PKG_DIR, fn), "r", encoding="utf-8") as fh:
            for ln, line in enumerate(fh, 1):
                if line.lstrip().startswith("#"):
                    continue
                for pat in forbidden:
                    if re.search(pat, line):
                        hits.append({"file": fn, "line": ln, "text": line.strip()[:80]})
    return {"check": "no_time_driven_outputs", "files_scanned": scanned, "hits": hits,
            "passed": len(hits) == 0, "note": "no reported metric is a function of wall-clock time"}


def run_audit(verbose=True):
    checks = [check_no_actuator_on_beam(), check_both_contribute(),
              check_handoff_invariance(), check_no_time_driven_outputs()]
    all_pass = all(c["passed"] for c in checks)
    if verbose:
        print("\n=== COOPERATION VERIFICATION (measured, re-runnable) ===")
        for c in checks:
            print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['check']}")
        print(f"\n  verdict: {'ALL CHECKS PASS' if all_pass else 'see above'}")
    return {"checks": checks, "all_passed": all_pass}

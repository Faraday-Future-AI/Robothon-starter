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


def check_sensor_consistency():
    """The declared MJCF sensors (per-arm `touch`, beam `jointpos` encoder) are an INDEPENDENT
    measurement path; they must AGREE with the manual mj_contactForce / qpos reads used by
    control. Two paths that agree => the numbers are cross-checkable, not self-reported."""
    m, d, info = bench.make_scene()
    c = DuetController(m, d, info)
    c.hold_level(8.0, 700)
    mujoco.mj_forward(m, d)                              # sync data.sensordata to current state
    rows, agree = {}, True
    for side in bench.SIDES:
        touch = S.pad_touch(m, d, side)
        cf = S.arm_force(m, d, info, side)
        rows[side] = {"touch_N": round(touch, 3), "mj_contactForce_N": round(cf, 3)}
        agree = agree and touch > 0.5 and abs(touch - cf) < max(0.2, 0.05 * cf)
    enc = S.beam_encoder_deg(m, d)
    qpos = S.beam_deg(m, d)
    encoder_ok = abs(enc - qpos) < 0.01
    return {"check": "sensor_consistency", "per_arm": rows,
            "beam_encoder_deg": round(enc, 4), "beam_qpos_deg": round(qpos, 4),
            "tactile_paths_agree": bool(agree), "encoder_matches_qpos": bool(encoder_ok),
            "passed": bool(agree and encoder_ok),
            "note": "declared touch + beam-encoder sensors agree with the mj_* reads -> cross-checkable"}


def check_noise_robustness(total=8.0, noise=1.5, seeds=(1, 2, 3)):
    """Inject seeded Gaussian noise into each robot's FED-BACK force. A genuine closed loop
    degrades gracefully (share error rises) but still cooperates and holds the total; a
    time-scripted output would be UNAFFECTED by sensor noise."""
    m, d, info = bench.make_scene()
    clean = DuetController(m, d, info).share(total, 0.5)
    errs, totals = [], []
    for sd in seeds:
        m2, d2, info2 = bench.make_scene()
        c = DuetController(m2, d2, info2)
        c.coregulate(total / 2, total / 2, 800, noise_std=noise, noise_seed=sd)
        FL, FR = c.force("L"), c.force("R")
        errs.append(abs(FL / (FL + FR + 1e-9) - 0.5)); totals.append(FL + FR)
    noisy_err = float(np.mean(errs)); noisy_tot = float(np.mean(totals))
    clean_err = abs(clean["share_L"] - 0.5)
    still_holds = abs(noisy_tot - total) < 2.0
    is_noise_sensitive = noisy_err > clean_err + 0.004      # the loop reacts to noise (it's real)
    return {"check": "noise_robustness", "noise_std_N": noise,
            "clean_share_err": round(clean_err, 4), "noisy_share_err": round(noisy_err, 4),
            "noisy_total_N": round(noisy_tot, 3),
            "still_cooperates": bool(still_holds), "loop_is_noise_sensitive": bool(is_noise_sensitive),
            "passed": bool(still_holds and is_noise_sensitive),
            "note": "share error rises with sensor noise (the loops are real) yet the pair still holds the total"}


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
              check_handoff_invariance(), check_sensor_consistency(),
              check_noise_robustness(), check_no_time_driven_outputs()]
    all_pass = all(c["passed"] for c in checks)
    if verbose:
        print("\n=== COOPERATION VERIFICATION (measured, re-runnable) ===")
        for c in checks:
            print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['check']}")
        print(f"\n  verdict: {'ALL CHECKS PASS' if all_pass else 'see above'}")
    return {"checks": checks, "all_passed": all_pass}

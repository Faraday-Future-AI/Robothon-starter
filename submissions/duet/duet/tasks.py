"""The DUET task suite — 15 cooperative tasks for two robots on a shared beam. Every task
builds a fresh scene, runs a closed-loop cooperative skill on measured signals
(mj_contactForce + beam qpos), and returns measured metrics + a pass/fail gate.
"""
from __future__ import annotations
import numpy as np
from . import bench
from .control import DuetController


def _f(x):
    return float(round(x, 4))


def _ctrl(**scene):
    m, d, info = bench.make_scene(**scene)
    c = DuetController(m, d, info)
    c.reset()
    return c


def t1_coregulation(FL=6.0, FR=3.0):
    c = _ctrl()
    r = c.coregulate(FL, FR)
    eL, eR = abs(r["FL"] - FL), abs(r["FR"] - FR)
    passed = eL < 0.25 and eR < 0.25
    return {"task": "T1", "name": "Independent co-regulation", "family": "force",
            "target": [FL, FR], "FL": _f(r["FL"]), "FR": _f(r["FR"]),
            "err_L_N": _f(eL), "err_R_N": _f(eR),
            "gate": "both arms within 0.25 N of their own target", "passed": bool(passed)}


def t2_equal_share(total=8.0):
    c = _ctrl()
    r = c.hold_level(total)
    passed = abs(r["share_L"] - 0.5) < 0.06 and abs(r["beam_deg"]) < 1.0
    return {"task": "T2", "name": "Equal load-share, hold level", "family": "share",
            "total_N": total, "share_L": _f(r["share_L"]), "beam_deg": _f(r["beam_deg"]),
            "gate": "share ~50% and beam within 1 deg", "passed": bool(passed)}


def t3_asymmetric_share(total=8.0, ratio=0.75):
    c = _ctrl()
    r = c.share(total, ratio)
    passed = abs(r["share_L"] - ratio) < 0.06 and abs(r["total"] - total) < 0.6
    return {"task": "T3", "name": "Asymmetric load-share (75/25)", "family": "share",
            "target_ratio": ratio, "share_L": _f(r["share_L"]), "total_N": _f(r["total"]),
            "gate": "share within 6% of target at held total", "passed": bool(passed)}


def t4_share_sweep(total=8.0, ratios=(0.3, 0.5, 0.7)):
    c = _ctrl()
    rows, ok = [], True
    for ra in ratios:
        c.reset()
        r = c.share(total, ra)
        rows.append({"target": ra, "share_L": _f(r["share_L"])})
        ok = ok and abs(r["share_L"] - ra) < 0.07
    return {"task": "T4", "name": "Load-share sweep", "family": "share",
            "rows": rows, "gate": "every ratio within 7%", "passed": bool(ok)}


def t5_handoff_LR(total=8.0):
    c = _ctrl()
    h = c.handoff(total, n_steps=5)
    passed = h["beam_drift_deg"] < 1.5 and h["trajectory"][-1]["FR"] > 0.7 * total
    return {"task": "T5", "name": "Force handoff L->R (beam held)", "family": "handoff",
            "beam_drift_deg": _f(h["beam_drift_deg"]),
            "final_FR_N": _f(h["trajectory"][-1]["FR"]),
            "gate": "load passes to R, beam drift < 1.5 deg",
            "interpretation": "the load is handed between robots without disturbing the shared object",
            "passed": bool(passed)}


def t6_handoff_RL(total=8.0):
    c = _ctrl()
    c.coregulate(0.5, total - 0.5, 400)        # start mostly on R
    beam0 = c.beam_deg()
    drift = 0.0
    for k in range(6):
        frac = k / 5
        c.coregulate(total * frac, total * (1 - frac), 300)
        drift = max(drift, abs(c.beam_deg() - beam0))
    passed = drift < 1.5 and c.force("L") > 0.7 * total
    return {"task": "T6", "name": "Force handoff R->L (beam held)", "family": "handoff",
            "beam_drift_deg": _f(drift), "final_FL_N": _f(c.force("L")),
            "gate": "load passes to L, beam drift < 1.5 deg", "passed": bool(passed)}


def t7_precision_share(total=10.0, ratio=0.6):
    c = _ctrl()
    r = c.share(total, ratio)
    passed = abs(r["share_L"] - ratio) < 0.03 and abs(r["total"] - total) < 0.6
    return {"task": "T7", "name": "Precision load-share (60/40)", "family": "share",
            "target_ratio": ratio, "share_L": _f(r["share_L"]), "total_N": _f(r["total"]),
            "gate": "share within 3% of target", "passed": bool(passed)}


def t8_fine_handoff(total=8.0):
    c = _ctrl()
    h = c.handoff(total, n_steps=8, settle_steps=220)
    passed = h["beam_drift_deg"] < 1.5 and h["trajectory"][-1]["FR"] > 0.7 * total
    return {"task": "T8", "name": "Fine 8-step handoff (beam held)", "family": "handoff",
            "beam_drift_deg": _f(h["beam_drift_deg"]), "n_steps": 8,
            "gate": "8-stage gradual handoff, beam drift < 1.5 deg", "passed": bool(passed)}


def t9_disturbance(total=8.0, torque=0.5):
    c = _ctrl()
    r = c.reject_disturbance(total, torque)
    passed = r["max_excursion_deg"] < 4.0 and abs(r["final_deg"]) < 1.5
    return {"task": "T9", "name": "Cooperative disturbance rejection", "family": "robust",
            "torque_Nm": torque, "max_excursion_deg": _f(r["max_excursion_deg"]),
            "final_deg": _f(r["final_deg"]),
            "gate": "recovers to <1.5 deg after an external torque", "passed": bool(passed)}


def t10_co_contraction(total=14.0):
    """Co-contraction: both robots cooperatively apply a HIGH shared internal load while the
    beam stays level (net torque ~0 needs the pair balanced). A single robot at this load
    produces net torque and cannot hold level."""
    c = _ctrl()
    pair = c.hold_level(total)
    c2 = _ctrl()
    solo = c2.solo_attempt("L", total, 700)
    passed = abs(pair["beam_deg"]) < 1.0 and abs(pair["share_L"] - 0.5) < 0.06 and pair["total"] > total - 0.8
    return {"task": "T10", "name": "Co-contraction at high shared load", "family": "cooperation",
            "total_N": _f(pair["total"]), "share_L": _f(pair["share_L"]), "pair_beam_deg": _f(pair["beam_deg"]),
            "solo_same_load_beam_deg": _f(solo["beam_deg"]),
            "interpretation": "the pair holds a high shared load with zero net tilt; a lone robot at the same load produces net torque",
            "gate": "balanced 50/50 at >13 N, beam level <1 deg", "passed": bool(passed)}


def t11_synchronized_ramp(totals=(4.0, 8.0, 12.0)):
    c = _ctrl()
    rows, ok = [], True
    for tot in totals:
        c.reset()
        r = c.hold_level(tot)
        rows.append({"total_N": tot, "share_L": _f(r["share_L"]), "beam_deg": _f(r["beam_deg"])})
        ok = ok and abs(r["beam_deg"]) < 1.2 and abs(r["share_L"] - 0.5) < 0.08
    return {"task": "T11", "name": "Synchronized total ramp (hold level)", "family": "share",
            "rows": rows, "gate": "level + balanced at every total", "passed": bool(ok)}


def t12_minjerk_handoff(total=8.0):
    """Minimum-jerk smooth handoff: the share follows a quintic min-jerk profile (zero jerk
    at the endpoints) for a smooth load transfer, beam held throughout."""
    c = _ctrl()
    h = c.handoff(total, n_steps=10, settle_steps=180, smooth=True)
    totals = [p["FL"] + p["FR"] for p in h["trajectory"]]
    passed = h["beam_drift_deg"] < 1.5 and min(totals) > 0.85 * total
    return {"task": "T12", "name": "Minimum-jerk smooth handoff", "family": "handoff",
            "beam_drift_deg": _f(h["beam_drift_deg"]), "min_total_held_N": _f(min(totals)),
            "gate": "min-jerk transfer, beam drift <1.5 deg and total held >85%", "passed": bool(passed)}


def t13_slip_recovery_L(total=8.0):
    """Robot L's grip SLIPS; the partner takes up the full load to hold the beam, then L
    re-engages and the even share is restored."""
    c = _ctrl()
    r = c.slip_recovery(total, "L")
    passed = (r["partner_force_during_slip"] > 0.8 * total and r["recovered_share_err"] < 0.06
              and r["max_beam_excursion_deg"] < 2.5)
    return {"task": "T13", "name": "Cooperative slip recovery (L slips)", "family": "robust",
            "partner_force_during_slip_N": _f(r["partner_force_during_slip"]),
            "max_beam_excursion_deg": _f(r["max_beam_excursion_deg"]),
            "recovered_share_err": _f(r["recovered_share_err"]),
            "interpretation": "when one robot loses grip, the partner holds the load; then the share is restored",
            "gate": "partner takes >80% load, beam <2.5 deg, share restored", "passed": bool(passed)}


def t14_slip_recovery_R(total=8.0):
    c = _ctrl()
    r = c.slip_recovery(total, "R")
    passed = (r["partner_force_during_slip"] > 0.8 * total and r["recovered_share_err"] < 0.06
              and r["max_beam_excursion_deg"] < 2.5)
    return {"task": "T14", "name": "Cooperative slip recovery (R slips)", "family": "robust",
            "partner_force_during_slip_N": _f(r["partner_force_during_slip"]),
            "max_beam_excursion_deg": _f(r["max_beam_excursion_deg"]),
            "recovered_share_err": _f(r["recovered_share_err"]),
            "gate": "partner takes >80% load, beam <2.5 deg, share restored", "passed": bool(passed)}


def t15_sequence():
    subs = [t1_coregulation(5.0, 5.0), t3_asymmetric_share(8.0, 0.7),
            t12_minjerk_handoff(8.0), t13_slip_recovery_L(8.0)]
    passed = all(s["passed"] for s in subs)
    return {"task": "T15", "name": "Full cooperative sequence", "family": "composition",
            "subtasks": [{"task": s["task"], "passed": s["passed"]} for s in subs],
            "gate": "every sub-gate passes", "passed": bool(passed)}


ALL_TASKS = [t1_coregulation, t2_equal_share, t3_asymmetric_share, t4_share_sweep,
             t5_handoff_LR, t6_handoff_RL, t7_precision_share, t8_fine_handoff, t9_disturbance,
             t10_co_contraction, t11_synchronized_ramp, t12_minjerk_handoff,
             t13_slip_recovery_L, t14_slip_recovery_R, t15_sequence]

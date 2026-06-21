"""The Astralabe task suite — 13 closed-loop calibration tasks.

Every task: builds a fresh scene, runs a closed-loop skill that feeds back on a MEASURED
signal (mj_contactForce or dial qpos), and returns a result dict with the measured
metric(s) and a pass/fail gate. No task DOF is ever actuated; the dial moves only under
fingertip friction.

Theme (observatory calibration console):
  platen = fixed force pad (micrometer seat)   |   dial = vernier setting-circle
Two reliable primitives underlie everything: contact-force regulation and friction
rotary indexing. Six force-control tasks, six rotary tasks, one full sequence.
"""
from __future__ import annotations
import numpy as np
import mujoco
from . import bench, sensors as S
from .control import Controller


def _f(x):
    return float(x)


def _ctrl(**scene):
    m, d, info = bench.make_scene(**scene)
    return Controller(m, d, info), m, d, info


# ====================== FORCE-CONTROL FAMILY (micrometer platen) ========================
def t1_force_regulation(target=4.0):
    c, *_ = _ctrl(want_dial=False, want_pad=True)
    r = c.regulate_force("pad_g", target)
    passed = r["rmse"] < 0.10 and r["n_contact"] >= 2
    return {"task": "T1", "name": "Platen force regulation", "family": "force",
            "target_N": target, "measured_N": _f(round(r["force"], 3)),
            "rmse_N": _f(round(r["rmse"], 4)), "fingers_in_contact": r["n_contact"],
            "gate": "RMSE < 0.10 N and >=2 fingers", "passed": bool(passed)}


def t2_delicate_touch(target=0.5):
    c, *_ = _ctrl(want_dial=False, want_pad=True)
    r = c.regulate_force("pad_g", target)
    passed = r["rmse"] < 0.05 and abs(r["force"] - target) < 0.1
    return {"task": "T2", "name": "Delicate touch (fine force)", "family": "force",
            "target_N": target, "measured_N": _f(round(r["force"], 3)),
            "rmse_N": _f(round(r["rmse"], 4)),
            "gate": "RMSE < 0.05 N at 0.5 N setpoint", "passed": bool(passed)}


def t3_firm_seat(target=8.0):
    c, *_ = _ctrl(want_dial=False, want_pad=True)
    r = c.regulate_force("pad_g", target, fmax=1.62)
    passed = r["rmse"] < 0.2 and abs(r["force"] - target) < 0.3
    return {"task": "T3", "name": "Firm seat (high force)", "family": "force",
            "target_N": target, "measured_N": _f(round(r["force"], 3)),
            "rmse_N": _f(round(r["rmse"], 4)),
            "gate": "reaches 8 N, RMSE < 0.2 N", "passed": bool(passed)}


def t4_force_staircase(levels=(2.0, 4.0, 6.0)):
    c, *_ = _ctrl(want_dial=False, want_pad=True)
    rows, ok = [], True
    for lv in levels:
        r = c.regulate_force("pad_g", lv)
        rows.append({"target_N": lv, "measured_N": _f(round(r["force"], 3)),
                     "rmse_N": _f(round(r["rmse"], 4))})
        ok = ok and r["rmse"] < 0.15
    return {"task": "T4", "name": "Force staircase track", "family": "force",
            "levels": rows, "gate": "every level RMSE < 0.15 N", "passed": bool(ok)}


def t5_coordinated_pinch(target=3.0):
    c, *_ = _ctrl(want_dial=False, want_pad=True)
    r = c.regulate_force("pad_g", target, active={"thumb", "index", "middle"})
    passed = r["rmse"] < 0.12 and r["n_contact"] >= 2
    return {"task": "T5", "name": "Three-finger coordinated pinch", "family": "force",
            "target_N": target, "measured_N": _f(round(r["force"], 3)),
            "rmse_N": _f(round(r["rmse"], 4)), "fingers_in_contact": r["n_contact"],
            "gate": "RMSE < 0.12 N with finger subset", "passed": bool(passed)}


def t6_seat_threshold(seat_N=5.0, detent_N=2.0):
    c, *_ = _ctrl(want_dial=False, want_pad=True)
    seat = c.regulate_force("pad_g", seat_N)
    back = c.regulate_force("pad_g", detent_N)
    passed = abs(back["force"] - detent_N) < 0.3 and seat["force"] >= seat_N - 0.3
    return {"task": "T6", "name": "Force-threshold seat + detent", "family": "force",
            "seat_target_N": seat_N, "seat_measured_N": _f(round(seat["force"], 3)),
            "detent_target_N": detent_N, "detent_measured_N": _f(round(back["force"], 3)),
            "gate": "seated >= target, detent within 0.3 N", "passed": bool(passed)}


# ====================== ROTARY FAMILY (un-actuated vernier dial) =========================
def t7_coarse_slew(target_deg=22.0):
    c, *_ = _ctrl(want_dial=True)
    r = c.index_dial(target_deg, tol_deg=0.8)
    passed = abs(r["error_deg"]) < 2.0
    return {"task": "T7", "name": "Coarse dial slew", "family": "rotary",
            "target_deg": _f(r["target_deg"]), "final_deg": _f(round(r["final_deg"], 3)),
            "error_deg": _f(round(r["error_deg"], 3)), "strokes": r["strokes"],
            "gate": "|error| < 2.0 deg", "passed": bool(passed)}


def t8_fine_index(target_deg=12.5):
    c, *_ = _ctrl(want_dial=True)
    r = c.index_dial(target_deg, tol_deg=0.6)
    h = c.hold_dial(400)
    passed = abs(r["error_deg"]) < 1.0 and h["drift_deg"] < 0.5
    return {"task": "T8", "name": "Fine dial index + hold (HERO)", "family": "rotary",
            "target_deg": _f(r["target_deg"]), "final_deg": _f(round(r["final_deg"], 3)),
            "error_deg": _f(round(r["error_deg"], 3)),
            "hold_drift_deg": _f(round(h["drift_deg"], 4)), "strokes": r["strokes"],
            "gate": "|error| < 1.0 deg and hold drift < 0.5 deg", "passed": bool(passed)}


def t9_slot_index(slots_deg=(6.0, 12.0, 18.0, 24.0)):
    c, *_ = _ctrl(want_dial=True)
    c.settle(220)
    start = c.dial_deg()
    rows, ok = [], True
    for sd in slots_deg:
        step = sd - abs(c.dial_deg() - start)
        if step > 0:
            c.index_dial(step, tol_deg=0.6)
        reached = abs(c.dial_deg() - start)
        err = reached - sd
        rows.append({"slot_deg": sd, "reached_deg": _f(round(reached, 2)),
                     "error_deg": _f(round(err, 3))})
        ok = ok and abs(err) < 1.5
    return {"task": "T9", "name": "Filter-wheel slot index", "family": "rotary",
            "slots": rows, "gate": "every slot |error| < 1.5 deg", "passed": bool(ok)}


def t10_large_range(target_deg=40.0):
    c, *_ = _ctrl(want_dial=True)
    r = c.index_dial(target_deg, tol_deg=1.0)
    passed = abs(r["error_deg"]) < 2.5
    return {"task": "T10", "name": "Large-range index", "family": "rotary",
            "target_deg": _f(r["target_deg"]), "final_deg": _f(round(r["final_deg"], 3)),
            "error_deg": _f(round(r["error_deg"], 3)), "strokes": r["strokes"],
            "gate": "|error| < 2.5 deg over 40 deg", "passed": bool(passed)}


def t11_stall_proof():
    c, *_ = _ctrl(want_dial=True)
    r = c.index_dial(10.0, tol_deg=0.8)
    driven = abs(r["final_deg"])
    st = c.stall_test(8)
    passed = driven > 5.0 and st["moved_deg"] < 1.0
    return {"task": "T11", "name": "Anti-slip stall proof (HERO)", "family": "rotary/honesty",
            "driven_with_contact_deg": _f(round(driven, 2)),
            "moved_without_contact_deg": _f(round(st["moved_deg"], 4)),
            "interpretation": "a directly-actuated (faked) hinge cannot stall when finger force is removed",
            "gate": "turns >5 deg with contact, <1 deg without", "passed": bool(passed)}


def t12_disturbance(setpoint_deg=15.0, kick=12.0):
    c, m, d, info = _ctrl(want_dial=True)
    c.index_dial(setpoint_deg, tol_deg=0.6)
    set_angle = c.dial_deg()
    _, dof = S.jadr(m, "dial_j")
    d.qvel[dof] += kick                                 # external angular impulse (unwinds dial)
    for _ in range(120):
        c.drive(0.20); c.step(1)
    bump = abs(c.dial_deg() - set_angle)
    c.settle(60, 0.55)
    strokes = 0
    while c.dial_deg() - set_angle > 0.7 and strokes < 50:
        c._power_stroke(1.0, contact=True); strokes += 1
    recovered_err = abs(c.dial_deg() - set_angle)
    passed = bump > 2.0 and recovered_err < 2.0
    return {"task": "T12", "name": "Disturbance rejection", "family": "rotary",
            "setpoint_deg": _f(round(set_angle, 2)), "disturbance_bump_deg": _f(round(bump, 2)),
            "recovered_error_deg": _f(round(recovered_err, 3)), "recovery_strokes": strokes,
            "gate": "bump > 2 deg, recovered within 2 deg", "passed": bool(passed)}


# ====================== COMPOSITION =====================================================
def t13_sequence():
    subs = [t1_force_regulation(4.0), t7_coarse_slew(18.0), t8_fine_index(9.0),
            t6_seat_threshold(5.0, 2.0)]
    passed = all(s["passed"] for s in subs)
    return {"task": "T13", "name": "Full calibration sequence", "family": "composition",
            "subtasks": [{"task": s["task"], "passed": s["passed"]} for s in subs],
            "gate": "every sub-gate passes", "passed": bool(passed)}


ALL_TASKS = [t1_force_regulation, t2_delicate_touch, t3_firm_seat, t4_force_staircase,
             t5_coordinated_pinch, t6_seat_threshold, t7_coarse_slew, t8_fine_index,
             t9_slot_index, t10_large_range, t11_stall_proof, t12_disturbance, t13_sequence]

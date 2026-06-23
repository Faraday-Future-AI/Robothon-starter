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
from .grasp import GraspController


def _f(x):
    return float(x)


def _ctrl(**scene):
    m, d, info = bench.make_scene(**scene)
    return Controller(m, d, info), m, d, info


def _grasp(shape="knob", **obj):
    m, d, info = bench.make_grasp_scene(shape=shape, obj_kwargs=(obj or None))
    return GraspController(m, d, info), m, d, info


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


# ====================== FREE-OBJECT DEXTERITY FAMILY (socket part pick) ==================
# A wrist-mounted five-finger hand extracts a FREE part (no actuator) from a socket fixture by
# form-closure grasp, lifts it clear against gravity, holds it, recovers from slip, and places
# it. The part moves only under real fingertip contact — never a written qpos or applied force.
def t14_socket_extraction(mass=0.040, fric=1.3):
    g, *_ = _grasp(mass=mass, fric=fric)
    g.settle_open(160)
    gr = g.approach_and_grasp()
    lf = g.extract_lift(adaptive=True)
    hd = g.hold(250)
    passed = lf["held"] and hd["hold_drift_m"] < 0.012 and gr["seated"]
    return {"task": "T14", "name": "Socket part extraction + lift + hold (HERO)", "family": "dexterity",
            "grasp_force_N": _f(round(gr["grip_force_N"], 3)),
            "lift_rise_mm": _f(round(lf["rise_m"] * 1000, 2)),
            "hold_drift_mm": _f(round(hd["hold_drift_m"] * 1000, 3)),
            "min_grip_N": _f(round(lf["min_grip_N"], 3)),
            "gate": "part lifted >50 mm clear of the socket and held (drift < 12 mm)",
            "passed": bool(passed)}


def t15_slip_recovery(mass=0.095, fric=0.9):
    """A part too heavy for the initial grip: the closed-loop slip-recovery ratchet (triggered
    by the measured part-lag / grip-sag / negative friction-cone margin) tightens the fingers
    under the cap on the SAME 500 Hz control tick until it holds — a fast tactile reflex."""
    g, *_ = _grasp(mass=mass, fric=fric)
    g.settle_open(150)
    g.approach_and_grasp()
    lf = g.extract_lift(adaptive=True)
    passed = lf["held"] and lf["tightenings"] > 0
    return {"task": "T15", "name": "Heavy-part slip recovery (fast tactile reflex)", "family": "dexterity",
            "part_mass_kg": mass, "lift_rise_mm": _f(round(lf["rise_m"] * 1000, 2)),
            "recovery_tightenings": lf["tightenings"], "min_grip_N": _f(round(lf["min_grip_N"], 3)),
            "min_cone_margin_N": _f(lf["min_cone_margin_N"]),
            "reflex_latency_ms": _f(lf["reflex_latency_ms"]),
            "gate": "heavy part held only after closed-loop grip recovery fires (>0 tightenings)",
            "passed": bool(passed)}


def t20_cap_twist(mass=0.05, fric=1.2, command_deg=180.0):
    """In-hand cap re-indexing: with the part seated in its socket (anti-fling), the wrist yaw —
    axis through the part — keys the cap fins and rotates the part about its own axis. The part
    is un-actuated; the achieved angle is a direct read of its free-joint quaternion."""
    g, *_ = _grasp(shape="capnut", mass=mass, fric=fric)
    g.settle_open(150)
    g.approach_and_grasp()
    tw = g.twist_cap(command_deg)
    passed = tw["achieved_deg"] > 30.0 and tw["still_held"] and tw["xy_drift_mm"] < 14.0
    return {"task": "T20", "name": "In-hand cap-twist re-indexing (HERO)", "family": "dexterity",
            "achieved_twist_deg": _f(round(tw["achieved_deg"], 1)),
            "xy_drift_mm": _f(round(tw["xy_drift_mm"], 2)), "still_held": bool(tw["still_held"]),
            "gate": "part re-indexed >30 deg in-hand and stays gripped + seated (xy drift < 14 mm)",
            "passed": bool(passed)}


def t22_uncap_mission(mass=0.05, fric=1.2):
    """The integrated mission — ONE continuous, sensor-GATED workflow on a single free part:
    grasp -> in-hand uncap (cap-twist) -> extract & lift -> steady hold -> deliver (place).
    Each phase only starts when the previous phase's MEASURED gate is met (force-closure before
    twist, twist confirmed before lift, lift confirmed before place) — skills that depend on each
    other, not run side-by-side. Every number is a direct mj_* read; no object is actuated."""
    g, *_ = _grasp(shape="capnut", mass=mass, fric=fric)
    g.settle_open(150)
    phases = []
    # phase 1: five-finger force-closure grasp (gate: grip force seated)
    gr = g.approach_and_grasp()
    p1 = gr["seated"] and gr["grip_force_N"] > 1.0
    phases.append({"phase": "1_grasp", "grip_force_N": _f(round(gr["grip_force_N"], 2)), "passed": bool(p1)})
    # phase 2: in-hand uncap — only after force-closure (gate: re-index >= 30 deg)
    tw = {"achieved_deg": 0.0, "still_held": False}
    if p1:
        tw = g.twist_cap(180.0)
    p2 = p1 and tw["achieved_deg"] > 30.0 and tw["still_held"]
    phases.append({"phase": "2_uncap_twist", "twist_deg": _f(round(tw["achieved_deg"], 1)), "passed": bool(p2)})
    # phase 3: extract + lift clear — only after uncap (gate: lifted clear, with slip reflex)
    lf = {"rise_m": 0.0, "held": False, "reflex_latency_ms": None}
    if p2:
        lf = g.extract_lift(adaptive=True)
    p3 = p2 and lf["held"]
    phases.append({"phase": "3_lift", "lift_rise_mm": _f(round(lf["rise_m"] * 1000, 1)),
                   "reflex_latency_ms": lf.get("reflex_latency_ms"), "passed": bool(p3)})
    # phase 4: steady hold (gate: drift small)
    hd = {"hold_drift_m": 1.0}
    if p3:
        hd = g.hold(150)
    p4 = p3 and hd["hold_drift_m"] < 0.015
    phases.append({"phase": "4_hold", "hold_drift_mm": _f(round(hd["hold_drift_m"] * 1000, 2)), "passed": bool(p4)})
    # phase 5: deliver (place + release)
    pb = {"placed_z": 1.0}
    if p4:
        pb = g.place_back()
    p5 = p4 and pb["placed_z"] < 0.080          # lowered back down to the bench (released from the lift)
    phases.append({"phase": "5_deliver", "placed_z_mm": _f(round(pb["placed_z"] * 1000, 1)), "passed": bool(p5)})
    passed = all(p["passed"] for p in phases)
    return {"task": "T22", "name": "Integrated uncap-and-deliver mission (HERO)",
            "family": "dexterity/integration", "phases": phases,
            "gate": "all 5 sensor-gated phases pass in sequence (grasp->uncap->lift->hold->deliver)",
            "passed": bool(passed)}


def t21_friction_cone(mass=0.05, fric=1.0):
    """Tactile friction-cone sensing: grasp + lift, then read the per-fingertip Coulomb margin
    mu*fn - |ft| straight from mj_contactForce on >=3 contacts. A real grasp sits near the cone
    boundary (small positive margin); a faked one has no measurable contact margin."""
    g, *_ = _grasp(mass=mass, fric=fric)
    g.settle_open(150)
    g.approach_and_grasp()
    g.extract_lift(adaptive=True)
    g.hold(120)
    margins, mmin, ncon = g.cone_margin()
    passed = ncon >= 3 and mmin > -0.05 and g.grip_force() > 0.5
    return {"task": "T21", "name": "Friction-cone tactile margin", "family": "dexterity",
            "contacts": ncon, "min_cone_margin_N": _f(round(mmin, 4)),
            "grip_force_N": _f(round(g.grip_force(), 3)),
            "gate": "grip margin mu*fn-|ft| measured on >=3 real contacts, at/above the cone boundary",
            "passed": bool(passed)}


def t16_grasp_robustness(n=4, seed=5):
    rng = np.random.default_rng(seed)
    rows, ok = [], True
    for _ in range(n):
        mass = float(rng.uniform(0.032, 0.058))
        fric = float(rng.uniform(0.7, 1.9))
        g, *_ = _grasp(mass=mass, fric=fric)
        g.settle_open(140)
        g.approach_and_grasp()
        lf = g.extract_lift(adaptive=True)
        hd = g.hold(160)
        held = lf["held"] and hd["hold_drift_m"] < 0.012
        rows.append({"mass_kg": round(mass, 4), "fric": round(fric, 2),
                     "rise_mm": round(lf["rise_m"] * 1000, 1), "held": bool(held)})
        ok = ok and held
    return {"task": "T16", "name": "Grasp under domain randomization", "family": "dexterity",
            "trials": rows, "gate": "every randomized (mass, friction) part lifted + held",
            "passed": bool(ok)}


def t17_release_drop():
    """Honesty: lift the part, then OPEN the hand. An un-actuated part held only by contact
    MUST fall — a teleported/scripted 'grasp' would not."""
    g, *_ = _grasp(mass=0.045, fric=1.3)
    g.settle_open(150)
    g.approach_and_grasp()
    lf = g.extract_lift(adaptive=True)
    dr = g.release_drop_test()
    passed = lf["held"] and dr["fell"]
    return {"task": "T17", "name": "Release-drop honesty (un-actuated part falls)", "family": "dexterity/honesty",
            "lifted_mm": _f(round(lf["rise_m"] * 1000, 2)),
            "dropped_on_release_mm": _f(round(dr["dropped_m"] * 1000, 2)),
            "interpretation": "the held part is un-actuated; releasing the grip drops it",
            "gate": "part lifted, then falls > 40 mm when the hand opens", "passed": bool(passed)}


def t18_place_down():
    g, *_ = _grasp(mass=0.045, fric=1.3)
    g.settle_open(150)
    g.approach_and_grasp()
    g.extract_lift(adaptive=True)
    g.hold(120)
    pb = g.place_back()
    placed = pb["placed_z"] < 0.075 and g.grip_force() < 0.5
    return {"task": "T18", "name": "Controlled place-down + release", "family": "dexterity",
            "placed_z_mm": _f(round(pb["placed_z"] * 1000, 2)),
            "gate": "part lowered and released to rest (grip released)", "passed": bool(placed)}


def t19_dexterity_sequence():
    g, *_ = _grasp(mass=0.050, fric=1.2)
    g.settle_open(150)
    gr = g.approach_and_grasp()
    lf = g.extract_lift(adaptive=True)
    hd = g.hold(180)
    pb = g.place_back()
    subs = [("grasp", gr["seated"]), ("lift", lf["held"]),
            ("hold", hd["hold_drift_m"] < 0.015), ("place", pb["placed_z"] < 0.075)]
    passed = all(ok for _, ok in subs)
    return {"task": "T19", "name": "Full pick-lift-hold-place sequence", "family": "dexterity/composition",
            "subtasks": [{"step": k, "passed": bool(v)} for k, v in subs],
            "gate": "grasp + lift + steady hold + place all pass", "passed": bool(passed)}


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
             t9_slot_index, t10_large_range, t11_stall_proof, t12_disturbance, t13_sequence,
             t14_socket_extraction, t15_slip_recovery, t16_grasp_robustness, t17_release_drop,
             t18_place_down, t19_dexterity_sequence, t20_cap_twist, t21_friction_cone,
             t22_uncap_mission]

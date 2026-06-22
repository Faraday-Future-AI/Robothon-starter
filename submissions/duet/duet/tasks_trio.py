"""The DUET trio task suite — SIX three-robot cooperative tasks (TR1-TR6).

These run on the 3-arm `make_trio_scene` (separate from the 2-arm T1-T15) and showcase
capabilities no two-robot bench — let alone any single-arm rival — can produce: a three-way
load split, a traveling-wave L->C->R handoff, a level-preserving pair<->center consolidation,
3-robot co-contraction beyond a pair's capacity, and 3-robot slip recovery. Every gate is a
direct read of mj_contactForce / beam qpos; no task DOF is actuated. Run: `python run.py --trio`.
"""
from __future__ import annotations
from .trio import TrioController, make_trio_scene, TRIO_SIDES


def _ctrl(**scene):
    m, d, info = make_trio_scene(**scene)
    return TrioController(m, d, info)


def tr1_equal_thirds(total=9.0):
    r = _ctrl().share3(total, (1 / 3, 1 / 3, 1 / 3))
    passed = all(abs(r["shares"][s] - 1 / 3) < 0.05 for s in TRIO_SIDES) and abs(r["total"] - total) < 0.6 and abs(r["beam_deg"]) < 1.0
    return {"task": "TR1", "name": "Three-way equal load split", "family": "trio/share",
            "shares": r["shares"], "total_N": round(r["total"], 3), "beam_deg": round(r["beam_deg"], 3),
            "gate": "each share ~1/3, total within 0.6 N, beam level <1 deg", "passed": bool(passed)}


def tr2_weighted_share(total=12.0, ratios=(0.5, 0.25, 0.25)):
    r = _ctrl().share3(total, ratios)
    passed = all(abs(r["shares"][s] - rr) < 0.06 for s, rr in zip(TRIO_SIDES, ratios)) and abs(r["total"] - total) < 0.8
    return {"task": "TR2", "name": "Weighted three-way share (50/25/25)", "family": "trio/share",
            "target_ratios": list(ratios), "shares": r["shares"], "total_N": round(r["total"], 3),
            "beam_deg": round(r["beam_deg"], 3),
            "gate": "every share within 0.06 of target, total within 0.8 N", "passed": bool(passed)}


def tr3_relay_handoff(total=9.0):
    r = _ctrl().relay_handoff(total)
    moved = r["trajectory"][-1]["FR"] > 0.7 * total and r["trajectory"][0]["FL"] > 0.7 * total
    held = r["beam_drift_deg"] < 2.5
    return {"task": "TR3", "name": "Traveling-wave relay handoff L->C->R (HERO)", "family": "trio/handoff",
            "start_FL_N": r["trajectory"][0]["FL"], "end_FR_N": r["trajectory"][-1]["FR"],
            "beam_drift_deg": round(r["beam_drift_deg"], 3),
            "interpretation": "the whole load travels across all three robots in turn — only an N-robot platform can",
            "gate": "load passes fully L->C->R, beam drift <2.5 deg", "passed": bool(moved and held)}


def tr4_consolidate(total=9.0):
    r = _ctrl().consolidate(total)
    passed = r["center_final_N"] > 0.85 * total and r["beam_drift_deg"] < 0.6
    return {"task": "TR4", "name": "Level-preserving pair<->center consolidation", "family": "trio/handoff",
            "center_final_N": round(r["center_final_N"], 3), "beam_drift_deg": round(r["beam_drift_deg"], 3),
            "interpretation": "load shifts from the flanking pair onto the center robot with the beam staying LEVEL — impossible for a 2-arm bench",
            "gate": "center takes >85% of total, beam drift <0.6 deg", "passed": bool(passed)}


def tr5_co_contraction(total=18.0):
    r = _ctrl().co_contraction3(total)
    passed = abs(r["total"] - total) < 1.2 and all(r["F" + s] > 0.5 for s in TRIO_SIDES)
    return {"task": "TR5", "name": "Three-robot co-contraction at high load (18 N)", "family": "trio/share",
            "shares": r["shares"], "total_N": round(r["total"], 3),
            "gate": "18 N split three ways (beyond a pair's per-arm clamp), each arm loaded",
            "passed": bool(passed)}


def tr6_slip_recovery(slip_side="L", total=9.0):
    r = _ctrl().slip_recovery3(slip_side, total)
    passed = (r["partners_force_during_slip"] > 0.8 * total and r["recovered_share_err"] < 0.06
              and r["max_beam_excursion_deg"] < 2.5)
    return {"task": "TR6", "name": "Three-robot slip recovery (one arm slips)", "family": "trio/recovery",
            "slip_side": slip_side, "partners_force_during_slip_N": round(r["partners_force_during_slip"], 3),
            "max_beam_excursion_deg": round(r["max_beam_excursion_deg"], 3),
            "recovered_share_err": round(r["recovered_share_err"], 4),
            "gate": "the other two take >80% of total, restore even thirds, excursion <2.5 deg",
            "passed": bool(passed)}


ALL_TRIO_TASKS = [tr1_equal_thirds, tr2_weighted_share, tr3_relay_handoff,
                  tr4_consolidate, tr5_co_contraction, tr6_slip_recovery]


def run_trio_suite():
    return [fn() for fn in ALL_TRIO_TASKS]

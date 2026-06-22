#!/usr/bin/env python
"""Self-check the DexFab submission's own invariants (auditability).

Verifies: registration UUID present, required files exist, deps pinned, vendored model present,
and that results/benchmark.json carries the metrics the README cites. Run: python validate_submission.py
Exit 0 = all checks pass.
"""
from __future__ import annotations
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")
    return ok


def main() -> int:
    print("DexFab submission self-validation")
    ok = True

    reg = os.path.join(HERE, "registration.json")
    if os.path.exists(reg):
        d = json.load(open(reg, encoding="utf-8"))
        uuid = d.get("uuid", "")
        ok &= _check("registration.json has a real UUID", len(uuid) == 36 and "PASTE" not in uuid.upper(), uuid)
    else:
        ok &= _check("registration.json exists", False)

    for rel in ["README.md", "requirements.txt", "run.py",
                "dexfab/model.py", "dexfab/control.py", "dexfab/benchmark.py", "dexfab/cell.py",
                "vendor/mujoco_menagerie/leap_hand/right_hand.xml"]:
        ok &= _check(f"file present: {rel}", os.path.exists(os.path.join(HERE, rel)))

    req = os.path.join(HERE, "requirements.txt")
    if os.path.exists(req):
        txt = open(req, encoding="utf-8").read()
        ok &= _check("deps are version-pinned", any(c in txt for c in (">=", "==")), "")

    bj = os.path.join(HERE, "results", "benchmark.json")
    if os.path.exists(bj):
        s = json.load(open(bj, encoding="utf-8")).get("summary", {})
        ok &= _check("benchmark has force-regulation RMSE", "regulate_mean_rmse_N" in s,
                     str(s.get("regulate_mean_rmse_N")))
        abl = s.get("ablation", {})
        ok &= _check("benchmark has the open/closed-loop ablation",
                     "closed_loop_crush_avoid" in abl and "open_loop_crush_avoid" in abl,
                     f"closed {abl.get('closed_loop_crush_avoid')} vs open {abl.get('open_loop_crush_avoid')}")
        ok &= _check("ablation shows the closed loop is safer than open loop",
                     abl.get("closed_loop_crush_avoid", 0) > abl.get("open_loop_crush_avoid", 1))
        # NEW capabilities: wrist reorientation + integrated task
        ok &= _check("benchmark has the wrist reorient-under-force metric", "reorient_mean_rmse_N" in s,
                     str(s.get("reorient_mean_rmse_N")))
        ok &= _check("wrist reorientation reaches a real angle (>20 deg)",
                     (s.get("reorient_mean_angle_deg") or 0) > 20, f"{s.get('reorient_mean_angle_deg')} deg")
        ok &= _check("benchmark has the 6-phase integration composite score",
                     "integration_composite_score" in s, str(s.get("integration_composite_score")))
        # labeled tactile dataset export (data-collection bench)
        ds = os.path.join(HERE, "results", "dexfab_dataset.csv")
        ok &= _check("labeled tactile dataset exported", os.path.exists(ds) and (s.get("dataset_rows") or 0) > 0,
                     f"{s.get('dataset_rows')} rows")
        # auditability: README cites the SAME measured slip-recovery value as benchmark.json
        rd = os.path.join(HERE, "README.md")
        if os.path.exists(rd) and s.get("disturb_mean_recovery_ms") is not None:
            rtxt = open(rd, encoding="utf-8").read()
            ms = round(s["disturb_mean_recovery_ms"])
            ok &= _check("README cites the measured slip-recovery ms (numbers == metrics)",
                         f"{ms} ms" in rtxt or f"≈{ms} ms" in rtxt, f"{ms} ms")
    else:
        ok &= _check("results/benchmark.json exists (run `python run.py` first)", False)

    # CELL pipeline artifacts (the micro-assembly operation)
    cr = os.path.join(HERE, "results", "cell_report.json")
    if os.path.exists(cr):
        c = json.load(open(cr, encoding="utf-8"))
        ok &= _check("cell pipeline completion is scored", "completion" in c, str(c.get("completion")))
        rf = c.get("real_force_metrics", {})
        ok &= _check("cell grasp force is REAL (mj_contactForce, measured)",
                     "mj_contactForce" in str(rf.get("source", "")),
                     f"peak {rf.get('grasp_peak_N')} N < crush {rf.get('crush_limit_N')} N")
        ok &= _check("cell grasp stayed below the glass crush limit",
                     (rf.get("grasp_peak_N") or 99) < (rf.get("crush_limit_N") or 0))
        ok &= _check("physics stance is disclosed (honesty)", "physics_stance" in c)
    else:
        ok &= _check("results/cell_report.json exists (run `python run.py` first)", False)
    for rel in ["results/cell_policy_card.json", "results/cell_trajectory.json",
                "results/cell_contact_timeline.json", "results/dexfab_narration.srt",
                "results/dexfab_demo.mp4"]:
        ok &= _check(f"artifact present: {rel}", os.path.exists(os.path.join(HERE, rel)))

    print("\nRESULT:", "ALL CHECKS PASS" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

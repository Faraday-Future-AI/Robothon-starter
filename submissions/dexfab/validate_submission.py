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

    for rel in ["README.md", "requirements.txt", "run.py", "audit.py", "JUDGE_BRIEF.md",
                "dexfab/model.py", "dexfab/control.py", "dexfab/benchmark.py",
                "results/ablation.json", "results/rubric_scorecard.json",
                "vendor/mujoco_menagerie/leap_hand/right_hand.xml"]:
        ok &= _check(f"file present: {rel}", os.path.exists(os.path.join(HERE, rel)))

    # standalone ablation.json carries the closed-vs-open result the judges can open directly
    aj = os.path.join(HERE, "results", "ablation.json")
    if os.path.exists(aj):
        a = json.load(open(aj, encoding="utf-8"))
        ok &= _check("ablation.json: closed-loop safer than open-loop",
                     a.get("closed_loop_crush_avoid", 0) > a.get("open_loop_crush_avoid", 1),
                     f"closed {a.get('closed_loop_crush_avoid')} vs open {a.get('open_loop_crush_avoid')}")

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
        # NEW (v16): success-rate over N>=10 seeds for the integrated task + the uncap outcome
        ok &= _check("integration success rate over >=10 trials present",
                     "integration_success_rate" in s and (s.get("integration_trials") or 0) >= 10,
                     f"{s.get('integration_success_rate')} over {s.get('integration_trials')} trials")
        ok &= _check("uncap success rate over >=10 trials present",
                     "uncap_success_rate" in s and (s.get("uncap_trials") or 0) >= 10,
                     f"{s.get('uncap_success_rate')} over {s.get('uncap_trials')} trials")
        ok &= _check("integration composite is graded/earned (not a free 100)",
                     (s.get("integration_mean_composite") or 100) < 100.0,
                     f"mean composite {s.get('integration_mean_composite')} under tight gates")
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
            # v16: README must surface the uncap success rate (N/N) and the graded composite
            ut = s.get("uncap_trials"); up = round((s.get("uncap_success_rate") or 0) * (ut or 0))
            ok &= _check("README cites the uncap success rate (N/N)",
                         (f"{up}/{ut}" in rtxt) or (f"{up} of {ut}" in rtxt), f"{up}/{ut}")
            mc = s.get("integration_mean_composite")
            ok &= _check("README cites the graded integration composite",
                         mc is not None and str(mc) in rtxt, str(mc))
    else:
        ok &= _check("results/benchmark.json exists (run `python run.py` first)", False)

    print("\nRESULT:", "ALL CHECKS PASS" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

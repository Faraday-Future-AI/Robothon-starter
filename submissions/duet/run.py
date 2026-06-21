#!/usr/bin/env python
"""DUET — The Two-Robot Cooperative Force Bench. One entry point.

    python run.py --eval     benchmark + cooperation audit + robustness + evidence (default)
    python run.py --bench    run the 15-task cooperative suite once
    python run.py --audit    run the 4-check cooperation verification
    python run.py --robustness   domain-randomization sweep
    python run.py --dataset  generate the cooperative dataset
    python run.py --export-model  write the MJCF model to results/
    python run.py --demo     render the captioned hero video (the handoff money-shot)
    python run.py --quick    fast smoke test
"""
from __future__ import annotations
import argparse
import sys


def main(argv=None):
    p = argparse.ArgumentParser(description="DUET — Two-Robot Cooperative Force Bench")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--robustness", action="store_true")
    p.add_argument("--dataset", action="store_true")
    p.add_argument("--export-model", action="store_true")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--reps", type=int, default=10)
    a = p.parse_args(argv)

    if a.demo:
        from duet import record_demo
        record_demo.make_video(); return 0
    if a.audit:
        from duet import coop_audit
        return 0 if coop_audit.run_audit()["all_passed"] else 1
    if a.robustness:
        from duet import benchmark
        r = benchmark.robustness_sweep(n=max(12, a.reps))
        print(f"robustness: {r['success_rate']*100:.0f}% over {r['trials']} randomized trials; "
              f"share err {r['share_abs_err_mean']}, handoff drift {r['handoff_drift_deg_mean']} deg")
        return 0 if r["success_rate"] >= 0.99 else 1
    if a.dataset:
        from duet import collect
        collect.collect_dataset(); return 0
    if getattr(a, "export_model"):
        import os
        from duet import bench
        os.makedirs("results", exist_ok=True)
        print("wrote", bench.export_model_xml(os.path.join("results", "duet_bench.xml"))); return 0
    if a.bench:
        from duet import benchmark
        rep = benchmark.run_full(reps=a.reps)
        return 0 if rep["summary"]["passed"] == rep["summary"]["total"] else 1
    if a.quick:
        from duet import benchmark, coop_audit
        rep = benchmark.run_full(reps=3); coop_audit.run_audit()
        return 0 if rep["summary"]["passed"] == rep["summary"]["total"] else 1

    from duet import evaluate
    out = evaluate.generate(reps=a.reps)
    ok = (out["report"]["summary"]["passed"] == out["report"]["summary"]["total"] and out["audit"]["all_passed"])
    print("\n" + ("ALL GREEN - suite 100% + cooperation audit all-pass" if ok else "see results above"))
    print("evidence pack: results/evidence/  (JUDGE_BRIEF.md + JSON artifacts)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

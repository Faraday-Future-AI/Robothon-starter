#!/usr/bin/env python
"""AMAZING — A Teleoperable Long-Horizon Console-Operations Mission. One entry point.

    python run.py --eval         benchmark + robustness + ablation + evidence pack (default)
    python run.py --bench        run the 17-task console suite once
    python run.py --robustness   domain-randomization sweep of the startup mission
    python run.py --dataset      record the console-operation demonstration dataset
    python run.py --export-model write the MJCF model to results/amazing_bench.xml
    python run.py --demo         render the captioned hero video (the mission)
    python run.py --teleop       interactive keyboard teleop (needs a display)
    python run.py --quick        fast smoke test
"""
from __future__ import annotations
import argparse
import sys


def main(argv=None):
    p = argparse.ArgumentParser(description="AMAZING — Teleoperable Console-Operations Mission")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--robustness", action="store_true")
    p.add_argument("--dataset", action="store_true")
    p.add_argument("--export-model", action="store_true")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--teleop", action="store_true")
    p.add_argument("--quick", action="store_true")
    a = p.parse_args(argv)

    if a.demo:
        from amazing import record_demo
        record_demo.make_video(); return 0
    if a.teleop:
        from amazing import teleop
        teleop.keyboard_teleop(); return 0
    if a.robustness:
        from amazing import benchmark
        r = benchmark.robustness_sweep(n=8)
        print(f"robustness: {r['success_rate']*100:.0f}% mission success over {r['trials']} randomized trials")
        return 0 if r["success_rate"] >= 0.99 else 1
    if a.dataset:
        from amazing import collect
        collect.collect_dataset(); return 0
    if getattr(a, "export_model"):
        import os
        from amazing import model
        os.makedirs("results", exist_ok=True)
        print("wrote", model.export_model_xml(os.path.join("results", "amazing_bench.xml"))); return 0
    if a.bench:
        from amazing import benchmark
        rep = benchmark.run_full()
        return 0 if rep["summary"]["passed"] == rep["summary"]["total"] else 1
    if a.quick:
        from amazing import benchmark
        rep = benchmark.run_full()
        return 0 if rep["summary"]["passed"] == rep["summary"]["total"] else 1

    from amazing import evaluate
    out = evaluate.generate()
    ok = out["report"]["summary"]["passed"] == out["report"]["summary"]["total"]
    print("\n" + ("ALL GREEN - suite 100%" if ok else "see results above"))
    print("evidence pack: results/evidence/  (JUDGE_BRIEF.md + JSON artifacts)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Astralabe — The Calibration Bench. One entry point.

    python run.py --eval     benchmark + honesty audit + evidence artifacts (default)
    python run.py --bench    run the 13-task suite once, print the table
    python run.py --audit    run only the 7-check honesty audit
    python run.py --demo     render the captioned hero video (results/demo.mp4)
    python run.py --quick    fast smoke test (suite once, few repeats)
"""
from __future__ import annotations
import argparse
import sys


def main(argv=None):
    p = argparse.ArgumentParser(description="Astralabe — The Calibration Bench")
    p.add_argument("--eval", action="store_true", help="benchmark + audit + robustness + ablation + evidence")
    p.add_argument("--bench", action="store_true", help="run the 13-task suite once")
    p.add_argument("--audit", action="store_true", help="run the honesty audit only")
    p.add_argument("--robustness", action="store_true", help="domain-randomization sweep")
    p.add_argument("--grasp", action="store_true", help="free-object grasp repeatability + slip-recovery ablation")
    p.add_argument("--ablation", action="store_true", help="closed-loop vs open-loop vs sensor-cut")
    p.add_argument("--dataset", action="store_true", help="generate the closed-loop dataset")
    p.add_argument("--policy", action="store_true", help="data-driven feed-forward precision vs closed-loop")
    p.add_argument("--export-model", action="store_true", help="save the MJCF model to results/")
    p.add_argument("--demo", action="store_true", help="render the hero video")
    p.add_argument("--quick", action="store_true", help="fast smoke test")
    p.add_argument("--reps", type=int, default=10, help="repeatability trials (default 10)")
    args = p.parse_args(argv)

    if args.demo:
        from astralabe import record_demo
        record_demo.make_video()
        return 0
    if args.robustness:
        from astralabe import benchmark
        r = benchmark.robustness_sweep(n=max(12, args.reps))
        print(f"robustness: {r['success_rate']*100:.0f}% success over {r['trials']} randomized trials; "
              f"rotary err {r['rotary_abs_err_deg_mean']}+/-{r['rotary_abs_err_deg_ci95']} deg "
              f"(worst {r['rotary_abs_err_deg_worst']}), force err {r['force_abs_err_N_mean']} N")
        return 0 if r["success_rate"] >= 0.99 else 1
    if args.grasp:
        from astralabe import benchmark
        gr = benchmark.grasp_repeatability(n=max(12, args.reps))
        ga = benchmark.grasp_ablation(n=6)
        print(f"grasp: {gr['success_rate']*100:.0f}% pick-and-lift over {gr['trials']} randomized "
              f"(mass, friction) parts; lift {gr['lift_rise_mm_mean']}+/-{gr['lift_rise_mm_ci95']} mm, "
              f"hold drift {gr['hold_drift_mm_mean']} mm")
        print(f"slip-recovery ablation (heavy {ga['heavy_mass_kg']} kg): fixed grip "
              f"{ga['fixed_grip_hold_rate']*100:.0f}% vs adaptive {ga['adaptive_grip_hold_rate']*100:.0f}% hold")
        return 0 if gr["success_rate"] >= 0.99 and ga["adaptive_grip_hold_rate"] >= 0.99 else 1
    if args.ablation:
        from astralabe import benchmark
        a = benchmark.ablation()
        print("ablation (closed-loop vs alternatives):")
        print(f"  rotary err: {a['rotary']['closed_loop_abs_err_deg']} deg closed vs "
              f"{a['rotary']['open_loop_abs_err_deg']} deg open")
        print(f"  force err : {a['force']['closed_loop_abs_err_N']} N closed vs "
              f"{a['force']['open_loop_abs_err_N']} N open vs {a['force']['sensor_cut_abs_err_N']} N sensor-cut")
        return 0
    if args.dataset:
        from astralabe import collect
        collect.collect_dataset()
        return 0
    if args.policy:
        from astralabe import policy
        print("calibrating stroke model on collected data, then comparing precision...")
        out = policy.compare_precision(verbose=True)
        print(f"\n  data-driven feed-forward is {out['precision_gain_x']}x tighter than pure "
              f"closed-loop ({out['feed_forward_abs_err_deg_mean']} deg vs "
              f"{out['closed_loop_abs_err_deg_mean']} deg).")
        return 0
    if getattr(args, "export_model"):
        import os
        from astralabe import bench
        os.makedirs("results", exist_ok=True)
        p2 = bench.export_model_xml(os.path.join("results", "astralabe_hand.xml"))
        print(f"wrote MJCF model -> {p2}")
        return 0
    if args.audit:
        from astralabe import audit
        rep = audit.run_audit()
        return 0 if rep["all_passed"] else 1
    if args.bench:
        from astralabe import benchmark
        rep = benchmark.run_full(reps=args.reps)
        return 0 if rep["summary"]["passed"] == rep["summary"]["total"] else 1
    if args.quick:
        from astralabe import benchmark, audit
        rep = benchmark.run_full(reps=3)
        audit.run_audit()
        return 0 if rep["summary"]["passed"] == rep["summary"]["total"] else 1

    # default: full evaluation + evidence pack
    from astralabe import evaluate
    out = evaluate.generate(reps=args.reps)
    ok = (out["report"]["summary"]["passed"] == out["report"]["summary"]["total"]
          and out["audit"]["all_passed"])
    print("\n" + ("ALL GREEN - suite 100% + audit all-pass" if ok else "see results above"))
    print("evidence pack: results/evidence/  (JUDGE_BRIEF.md + JSON artifacts)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

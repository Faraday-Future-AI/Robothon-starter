#!/usr/bin/env python3
"""Grip-stability benchmark: grasp + in-hand reorient, then hold the object
against lateral perturbations of increasing strength, measuring how far the
object drifts and whether it is retained.

This is the reliable, reproducible core capability of DexLab — a firm,
contact-regulated grip that rejects external disturbance. Results are written
to JSON and printed as a table.

    python bench.py                       # default perturbation sweep
    python bench.py --forces 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from run_demo import Config, run

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "dexlab_benchmark.json"
OBJECT_WEIGHT_N = 0.045 * 9.81  # sphere mass * g


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target-yaw", type=float, default=10.0)
    p.add_argument("--forces", type=float, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--output", type=Path, default=OUT)
    args = p.parse_args()

    rows = []
    for fz in args.forces:
        cfg = Config(target_yaw_deg=args.target_yaw,
                     perturb=fz > 0, perturb_force=fz)
        m, _ = run(cfg, render=False, fps=30, width=1280, height=720)
        rows.append({
            "perturb_force_N": fz,
            "x_object_weight": round(fz / OBJECT_WEIGHT_N, 1),
            "reached": m["reorient_reached"],
            "reorient_error_deg": m["reorient_final_error_deg"],
            "hold_drift_deg": m["hold_drift_deg"],
            "object_retained": m["object_retained"],
        })

    n_ok = sum(r["object_retained"] and (r["hold_drift_deg"] or 0) < 5 for r in rows)
    summary = {
        "benchmark": "in-hand reorient + grip stability under lateral perturbation",
        "robot": "LEAP Hand (16-DoF)",
        "target_yaw_deg": args.target_yaw,
        "object_weight_N": round(OBJECT_WEIGHT_N, 3),
        "n_trials": len(rows),
        "n_stable": n_ok,
        "trials": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n  Grip-stability benchmark — LEAP Hand  (object weight "
          f"{OBJECT_WEIGHT_N:.2f} N, reorient target {args.target_yaw:.0f}°)\n")
    print(f"  {'shove(N)':>9} {'xWeight':>8} {'reached':>8} {'err(deg)':>9} "
          f"{'drift(deg)':>11} {'held':>5}")
    print(f"  {'-'*9} {'-'*8} {'-'*8} {'-'*9} {'-'*11} {'-'*5}")
    for r in rows:
        print(f"  {r['perturb_force_N']:9.1f} {r['x_object_weight']:8.1f} "
              f"{str(r['reached']):>8} {r['reorient_error_deg']:9.2f} "
              f"{(r['hold_drift_deg'] or 0):11.2f} {str(r['object_retained']):>5}")
    print(f"\n  stable holds: {n_ok}/{len(rows)}   wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Newton's Cascade — a Franka Panda arms, fires, and rebuilds a Rube Goldberg
physics machine in MuJoCo. Every cascade event is measured from mj_step physics.

  python run.py              # full benchmark (20 seeds) + ablation -> results/
  python run.py --seeds 8    # benchmark with N seeds
  python run.py --collect    # export the arming (state, action) trajectory
  python run.py --demo       # render the narrated demo video -> results/demo.mp4
"""
from __future__ import annotations
import argparse
import time


def main():
    ap = argparse.ArgumentParser(description="Newton's Cascade — Franka Panda physics machine")
    ap.add_argument("--seeds", type=int, default=20, help="benchmark seeds (default 20)")
    ap.add_argument("--collect", action="store_true", help="export arming trajectory")
    ap.add_argument("--demo", action="store_true", help="render the demo video")
    args = ap.parse_args()

    if args.demo:
        from cascade.record_demo import record
        print("[OK] Demo video:", record())
        return
    if args.collect:
        from cascade import collect
        man = collect.collect_all()
        print(f"[OK] {man['n_trajectories']} trajectories -> results/trajectories/")
        return

    from cascade import benchmark
    print(f"[BAT_DAU] Newton's Cascade benchmark — {args.seeds} seeds + ablation")
    t0 = time.time()
    summary, rows = benchmark.run_all(n_seeds=args.seeds)
    dt = time.time() - t0
    ov = summary["overall"]; ab = summary["ablation"]
    print("\n========== TONG KET (NEWTON'S CASCADE) ==========")
    print(f"  end-to-end completion : {ov['completion_rate']*100:.0f}%  ({ov['n']} seeds)")
    print(f"  per-stage fire rate   : {[f'{r*100:.0f}%' for r in ov['per_stage_fire_rate']]}")
    print(f"  mean dominoes toppled : {ov['mean_dominoes_toppled']}")
    print(f"  ABLATION  closed-loop arm {ab['closed_loop_arm_completion']*100:.0f}%  "
          f"vs  open-loop nudge {ab['open_loop_nudge_completion']*100:.0f}%")
    print(f"  {args.seeds} runs in {dt:.0f}s  |  results/benchmark.json + physics_log.json")


if __name__ == "__main__":
    main()

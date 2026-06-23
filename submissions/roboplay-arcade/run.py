#!/usr/bin/env python
"""RoboPlay Arcade — a Franka Panda that plays a tabletop physics-games arcade.

Examples:
  python run.py                 # full benchmark (10 seeds) -> results/benchmark.{json,csv}
  python run.py --quick         # fast benchmark (3 seeds)
  python run.py --seeds 12      # benchmark with N seeds per game
  python run.py --game bowling  # benchmark a single game
  python run.py --collect       # export per-step (state, action) trajectories
  python run.py --demo          # render the arcade demo video -> results/demo.mp4
  python run.py --robustness    # domain-randomization study -> results/robustness.json + dr_robustness.png
"""
from __future__ import annotations
import argparse
import time


def main():
    ap = argparse.ArgumentParser(description="RoboPlay Arcade — Franka Panda physics games")
    ap.add_argument("--quick", action="store_true", help="fast benchmark (3 seeds)")
    ap.add_argument("--seeds", type=int, default=10, help="seeds per game (default 10)")
    ap.add_argument("--game", type=str, default=None, help="restrict to a single game")
    ap.add_argument("--collect", action="store_true",
                    help="export per-step trajectories -> results/trajectories/*.json")
    ap.add_argument("--demo", action="store_true", help="render the demo video")
    ap.add_argument("--robustness", action="store_true",
                    help="domain-randomization robustness study -> results/robustness.json + figure")
    args = ap.parse_args()

    from roboplay import engine
    games = [args.game] if args.game else engine.GAMES

    if args.robustness:
        from scripts import make_robustness
        make_robustness.main()
        return

    if args.demo:
        from roboplay.record_demo import record
        out = record()
        print(f"[OK] Demo video: {out}")
        return

    if args.collect:
        from roboplay import collect
        n = 3 if args.quick else args.seeds
        manifest = collect.collect_all(seeds=range(n), games=games)
        print(f"[OK] {manifest['n_trajectories']} trajectories "
              f"({manifest['total_samples']} samples) -> results/trajectories/")
        return

    from roboplay import benchmark
    n = 3 if args.quick else args.seeds
    print(f"[BAT_DAU] RoboPlay Arcade benchmark — games={games}, seeds=0..{n-1}")
    t0 = time.time()
    summary, rows = benchmark.run_all(seeds=range(n), games=games)
    dt = time.time() - t0

    print("\n========== TONG KET (ARCADE SCOREBOARD) ==========")
    for g, s in summary["per_game"].items():
        print(f"  {s['title']:18s}  {s['mean_points']:5.1f} pts  "
              f"|  win {s['success_rate']*100:3.0f}%  |  {s['headline']}")
    print(f"  {'-'*60}")
    print(f"  Overall mean: {summary['overall_mean_points']:.1f} pts / 100  "
          f"|  win rate {summary['overall_success_rate']*100:.0f}%")
    print(f"  {len(rows)} trials in {dt:.0f}s  |  results/benchmark.json + .csv")


if __name__ == "__main__":
    main()

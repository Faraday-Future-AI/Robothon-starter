#!/usr/bin/env python3
"""Run the three-mode comparison and write out the results table.

    python tools/run_eval.py --seeds 40 --out out/eval

Writes <out>.csv (one row per episode) and prints the summary table.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lightlag.eval import format_table, run_suite, summarise, write_csv  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30, help="number of episodes per mode")
    parser.add_argument("--start", type=int, default=0, help="first seed")
    parser.add_argument("--out", default="out/eval", help="output path prefix")
    parser.add_argument("--modes", default="teleop,auto,auto-guess,shared")
    args = parser.parse_args()

    modes = tuple(args.modes.split(","))
    seeds = range(args.start, args.start + args.seeds)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    started = time.time()

    def progress(seed, mode, result):
        mt = result.metrics
        flag = "OK " if mt.success else ("ABST" if mt.abstained else "  . ")
        print(
            f"[{time.time() - started:6.0f}s] seed {seed:3d} {mode:<7} {flag} "
            f"stages={int(mt.unlocked)}{int(mt.extracted)}{int(mt.seated)} "
            f"wrong={int(mt.wrong_part)} dmg={mt.damage_events} "
            f"peak={mt.peak_hardware_force:5.0f}N t={mt.duration:5.0f}s",
            flush=True,
        )

    rows = run_suite(seeds, modes=modes, progress=progress)
    write_csv(rows, f"{args.out}.csv")
    summary = summarise(rows, modes=modes)
    table = format_table(summary)
    print("\n" + table)
    with open(f"{args.out}.txt", "w") as fh:
        fh.write(table + "\n")
    print(f"\nwrote {args.out}.csv and {args.out}.txt in {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

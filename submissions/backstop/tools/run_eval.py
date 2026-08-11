#!/usr/bin/env python3
"""Run the blind-vs-guarded comparison.

    python tools/run_eval.py --seeds 40 --out out/eval
"""
from __future__ import annotations
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backstop.eval import by_fault, format_table, run_suite, summarise, write_csv  # noqa: E402

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", default="out/eval")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t0 = time.time()

    def progress(seed, mode, result):
        m = result.metrics
        print(f"[{time.time()-t0:6.0f}s] seed {seed:3d} {mode:<8} {m.fault:<5} "
              f"seated={m.seated}/3 det={int(m.detected)} FA={m.false_alarms} "
              f"rec={m.recoveries} dmg={m.damage_events} t={m.duration:4.0f}s", flush=True)

    rows = run_suite(range(args.start, args.start + args.seeds), progress=progress)
    write_csv(rows, f"{args.out}.csv")
    table = format_table(summarise(rows), by_fault(rows))
    print("\n" + table)
    with open(f"{args.out}.txt", "w") as fh:
        fh.write(table + "\n")
    print(f"\nwrote {args.out}.csv and {args.out}.txt in {time.time()-t0:.0f}s")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

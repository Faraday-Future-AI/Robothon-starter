#!/usr/bin/env python
"""DexFab — entry point benchmark dieu khien luc tactile (LEAP Hand / MuJoCo).

Vi du:
  python run.py                 # chay full benchmark -> results/benchmark.{json,csv}
  python run.py --quick         # chay nhanh (1 seed) de kiem tra
  python run.py --demo          # render video demo -> results/dexfab_demo.mp4
  python run.py --ablation      # closed-loop vs open-loop crush-avoidance (measured)
  python run.py --audit         # re-runnable honesty audit of the closed-loop claims
"""
from __future__ import annotations
import argparse
import time


def main():
    ap = argparse.ArgumentParser(description="DexFab tactile force-control bench")
    ap.add_argument("--quick", action="store_true", help="chay nhanh 1 seed")
    ap.add_argument("--seeds", type=int, default=3, help="so seed (mac dinh 3)")
    ap.add_argument("--demo", action="store_true", help="render video demo")
    ap.add_argument("--ablation", action="store_true", help="closed-loop vs open-loop crush-avoidance")
    ap.add_argument("--audit", action="store_true", help="re-runnable honesty audit")
    args = ap.parse_args()

    if args.demo:
        from dexfab.record_demo import record
        out = record()
        print(f"[OK] Video demo: {out}")
        return

    if args.audit:
        import audit
        audit.main()
        return

    if args.ablation:
        import json
        from dexfab.benchmark import ablation_open_vs_closed
        print("[BAT_DAU] ablation closed-loop vs open-loop (fragile parts, wide jitter)")
        print(json.dumps(ablation_open_vs_closed(), indent=2))
        return

    from dexfab.benchmark import run_all
    seeds = tuple(range(1 if args.quick else args.seeds))
    print(f"[BAT_DAU] DexFab benchmark — seeds={seeds}")
    t0 = time.time()
    summary, rows = run_all(seeds=seeds)
    dt = time.time() - t0
    print("\n========== TONG KET ==========")
    for k, v in summary.items():
        print(f"  {k:32s}: {v}")
    print(f"  thoi gian: {dt:.1f}s,  {len(rows)} trial")
    print("  Ket qua chi tiet: results/benchmark.json + results/benchmark.csv")


if __name__ == "__main__":
    main()

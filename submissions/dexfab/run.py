#!/usr/bin/env python
"""DexFab Cell — entry point: fragile-vial micro-assembly pipeline + closed-loop tactile force benchmark.

Mot lenh ra HET (giong cac bai top) — nhung MOI so lieu luc do THAT tu mo phong (mj_contactForce):
  python run.py                 # force benchmark + cell pipeline + artifacts + demo video
  python run.py --quick         # nhanh (1 seed, khong video)
  python run.py --demo          # chi render video demo + artifacts cell
  python run.py --no-video      # benchmark + artifacts, bo qua video
"""
from __future__ import annotations
import argparse
import os
import time


def main():
    ap = argparse.ArgumentParser(description="DexFab Cell — fragile-vial micro-assembly + force-control bench")
    ap.add_argument("--quick", action="store_true", help="chay nhanh 1 seed, bo video")
    ap.add_argument("--seeds", type=int, default=3, help="so seed (mac dinh 3)")
    ap.add_argument("--demo", action="store_true", help="chi render video demo cell + artifacts")
    ap.add_argument("--no-video", action="store_true", help="bo qua render video")
    args = ap.parse_args()

    RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

    if args.demo:
        from dexfab.cell import record_cell, write_cell_artifacts
        out, tele, rep, grasp = record_cell()
        a = write_cell_artifacts(tele, rep, grasp, RES)
        print(f"[OK] Cell demo: {out}  ·  completion={a['completion']}  ·  artifacts -> results/cell_*.json")
        return

    # 1) FORCE BENCHMARK THAT (mj_step, mj_contactForce) — la "eval" that, khac #1 dung numpy
    from dexfab.benchmark import run_all
    seeds = tuple(range(1 if args.quick else args.seeds))
    print(f"[BAT_DAU] DexFab force benchmark — seeds={seeds}")
    t0 = time.time()
    summary, rows = run_all(seeds=seeds)
    print("\n========== FORCE BENCHMARK (REAL) ==========")
    for k, v in summary.items():
        print(f"  {k:32s}: {v}")
    print(f"  thoi gian: {time.time()-t0:.1f}s,  {len(rows)} trial")

    # 2) CELL PIPELINE + artifacts (+ video)
    print("\n[BAT_DAU] DexFab Cell pipeline (pick -> grasp -> transport -> place -> confirm)...")
    bench_keys = ("regulate_mean_rmse_N", "fragile_crush_avoid_rate", "reorient_mean_rmse_N",
                  "integration_composite_score", "ablation")
    bench = {k: summary[k] for k in bench_keys if k in summary}
    if args.quick or args.no_video:
        from dexfab.cell import build_cell, run_cell, real_grasp_force, write_cell_artifacts
        import mujoco
        grasp = real_grasp_force(3.0, 640)
        m, refs = build_cell(); d = mujoco.MjData(m)
        tele, rep = run_cell(refs, m, d, grasp, n_frames=520)
        a = write_cell_artifacts(tele, rep, grasp, RES, bench)
    else:
        from dexfab.cell import record_cell, write_cell_artifacts
        out, tele, rep, grasp = record_cell()
        a = write_cell_artifacts(tele, rep, grasp, RES, bench)
        print(f"  demo video -> {out}")
    print(f"  pipeline completion = {a['completion']}  ·  conditions: {a['conditions']}")
    print("  artifacts -> results/cell_report.json, cell_policy_card.json, cell_trajectory.json, cell_contact_timeline.json, dexfab_narration.srt")
    print("  force benchmark -> results/benchmark.{json,csv}")


if __name__ == "__main__":
    main()

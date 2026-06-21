"""Benchmark: completion-rate over deterministic seeds + a closed-loop-vs-open-loop
ablation, all measured from physics. Writes results/benchmark.{json,csv} + physics_log.json.
"""
from __future__ import annotations
import csv
import json
import os
import numpy as np

from . import chain

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
N_STAGES = 4


def _agg(rows):
    n = len(rows)
    per_stage = []
    for s in range(N_STAGES):
        fired = sum(r.stages[s]["fired"] for r in rows)
        per_stage.append(round(fired / n, 3))
    return {
        "n": n,
        "completion_rate": round(sum(r.completed for r in rows) / n, 3),
        "per_stage_fire_rate": per_stage,
        "mean_dominoes_toppled": round(float(np.mean([r.n_dom_fell for r in rows])), 2),
    }


def run_all(n_seeds=20, tune=5, verbose=True):
    rows = []
    for s in range(n_seeds):
        res, _, _ = chain.run_cascade(s)
        rows.append(res)
        if verbose:
            tag = "OK " if res.completed else f"FAIL@{res.failure_stage}"
            print(f"  [seed {s:2d}] {tag}  dominoes {res.n_dom_fell}/{res.n_dom}  "
                  f"arm_push {res.arm_push_mm:.0f}mm")

    # ablation: closed-loop arm push vs open-loop blind nudge, same seeds
    if verbose:
        print("  [ablation] open-loop (blind nudge, no arm contact)...")
    open_rows = [chain.run_cascade(s, use_arm=False)[0] for s in range(n_seeds)]

    summary = {
        "n_seeds": n_seeds,
        "overall": _agg(rows),
        "tune_seeds_0_to_%d" % (tune - 1): _agg(rows[:tune]),
        "held_out_seeds_%d_to_%d" % (tune, n_seeds - 1): _agg(rows[tune:]),
        "ablation": {
            "closed_loop_arm_completion": _agg(rows)["completion_rate"],
            "open_loop_nudge_completion": _agg(open_rows)["completion_rate"],
            "note": "closed-loop = contact-confirmed arm push; open-loop = blind +x nudge, no arm",
        },
        "mean_arm_push_mm": round(float(np.mean([r.arm_push_mm for r in rows])), 1),
    }
    # per-seed table + physics log
    table = [{"seed": r.seed, "completed": r.completed, "failure_stage": r.failure_stage,
              "stage_fired": [s["fired"] for s in r.stages],
              "dominoes": f"{r.n_dom_fell}/{r.n_dom}"} for r in rows]
    physics = [{"seed": r.seed, "rows": r.physics} for r in rows]

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "benchmark.json"), "w", encoding="utf-8") as fp:
        json.dump({"summary": summary, "per_seed": table}, fp, indent=2, ensure_ascii=False, default=float)
    with open(os.path.join(RESULTS, "physics_log.json"), "w", encoding="utf-8") as fp:
        json.dump({"description": "predicted-vs-measured physics per seed (analytic vs MuJoCo)",
                   "seeds": physics}, fp, indent=2, ensure_ascii=False, default=float)
    with open(os.path.join(RESULTS, "benchmark.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp); w.writerow(["seed", "completed", "failure_stage", "dominoes"])
        for r in rows:
            w.writerow([r.seed, r.completed, r.failure_stage, f"{r.n_dom_fell}/{r.n_dom}"])
    return summary, rows

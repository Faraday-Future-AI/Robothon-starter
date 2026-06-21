"""Benchmark dinh luong cho DexFab — 4 task dieu khien luc tactile.

Chay grid (workpiece x target x seed), do metric that tu mo phong, xuat JSON + CSV.
Tat ca so lieu deu do tu physics — KHONG hard-code.
"""
from __future__ import annotations
import json
import math
import os
import numpy as np

from .model import build_model, PRESS_FINGERS
from .control import ForceController
from .parts import WORKPIECES

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
DT_CTRL = None   # dt cua 1 buoc dieu khien (substeps * timestep), set khi chay


def _seed_jitter(seed: int):
    """Jitter vi tri workpiece deterministic theo seed (+-1.5mm) — dat linh kien khong hoan hao."""
    rng = np.random.default_rng(seed)
    return tuple(rng.uniform(-0.0015, 0.0015, size=3) * np.array([1, 1, 0.6]))


def _mean_force(s):
    return float(np.mean([s["force"][f] for f in PRESS_FINGERS]))


def _settle_step(telemetry, target, tol=0.1):
    """Buoc dieu khien dau tien MA TU DO TRO DI moi ngon nam trong +-tol*target."""
    band = tol * target
    ok_from = None
    for i, s in enumerate(telemetry):
        if all(abs(s["force"][f] - target) <= band for f in PRESS_FINGERS):
            if ok_from is None:
                ok_from = i
        else:
            ok_from = None
    return ok_from


# ---------------- TASKS ----------------
def task_regulate(workpiece, target, seed):
    m, meta = build_model(workpiece, _seed_jitter(seed))
    c = ForceController(m, meta)
    c.reset()
    c.regulate(target, steps=900)
    dt = c.substeps * m.opt.timestep
    tail = c.telemetry[-150:]
    rmse = float(np.sqrt(np.mean([(s["force"][f] - target) ** 2 for s in tail for f in PRESS_FINGERS])))
    peak = max(max(s["force"][f] for f in PRESS_FINGERS) for s in c.telemetry)
    sstep = _settle_step(c.telemetry, target)
    return {
        "task": "regulate", "workpiece": workpiece, "target": target, "seed": seed,
        "rmse_N": round(rmse, 3),
        "settle_s": round(sstep * dt, 2) if sstep is not None else None,
        "peak_N": round(peak, 2),
        "final_force": {f: round(c.telemetry[-1]["force"][f], 2) for f in PRESS_FINGERS},
    }


def task_fragile(workpiece, seed):
    """Linh kien mong: nam o luc AN TOAN duoi nguong crush; do peak co vuot khong."""
    crush = WORKPIECES[workpiece].crush_force
    target = round(0.6 * crush, 2)            # luc grip an toan
    m, meta = build_model(workpiece, _seed_jitter(seed))
    c = ForceController(m, meta); c.reset(); c.regulate(target, steps=900)
    peak = max(max(s["force"][f] for f in PRESS_FINGERS) for s in c.telemetry)
    return {
        "task": "fragile", "workpiece": workpiece, "target": target, "seed": seed,
        "crush_N": crush, "peak_N": round(peak, 2),
        "crush_ok": bool(peak < crush), "margin_N": round(crush - peak, 2),
    }


def task_track(workpiece, seed):
    """Bam setpoint thay doi theo thoi gian (step profile)."""
    schedule = [(3.0, 220), (6.5, 220), (4.0, 220)]
    m, meta = build_model(workpiece, _seed_jitter(seed))
    c = ForceController(m, meta); c.reset()
    seg_err = []
    for tgt, steps in schedule:
        c.regulate(tgt, steps=steps)
        seg_tail = c.telemetry[-60:]
        e = float(np.sqrt(np.mean([(s["force"][f] - tgt) ** 2 for s in seg_tail for f in PRESS_FINGERS])))
        seg_err.append(round(e, 3))
    return {
        "task": "track", "workpiece": workpiece, "seed": seed,
        "schedule": [s[0] for s in schedule],
        "segment_rmse_N": seg_err, "mean_track_rmse_N": round(float(np.mean(seg_err)), 3),
    }


def task_disturb(workpiece, target, seed):
    """Khang nhieu: dang giu luc thi bi ngoai luc day, do do lech + thoi gian phuc hoi."""
    m, meta = build_model(workpiece, _seed_jitter(seed))
    c = ForceController(m, meta); c.reset()
    c.regulate(target, steps=500)
    base_idx = len(c.telemetry)
    c.apply_disturbance([3.0, 0.0, 0.8])      # huých dau ngon roi tiep xuc (+x)
    c.regulate(target, steps=160)
    dist_idx = len(c.telemetry)
    c.clear_disturbance()
    c.regulate(target, steps=400)
    dt = c.substeps * m.opt.timestep
    during = c.telemetry[base_idx:dist_idx]
    after = c.telemetry[dist_idx:]
    max_dev = max(abs(_mean_force(s) - target) for s in during) if during else 0.0
    rec = None
    for i, s in enumerate(after):
        if all(abs(s["force"][f] - target) <= 0.1 * target for f in PRESS_FINGERS):
            rec = i; break
    final_err = abs(_mean_force(c.telemetry[-1]) - target)
    return {
        "task": "disturb", "workpiece": workpiece, "target": target, "seed": seed,
        "max_dev_N": round(max_dev, 2),
        "recovery_s": round(rec * dt, 2) if rec is not None else None,
        "residual_err_N": round(final_err, 3),
    }


# ---------------- RUNNER ----------------
def ablation_open_vs_closed(n_seeds: int = 10, jitter_mm: float = 2.0):
    """ABLATION (measured value of the closed loop): on fragile parts under +-jitter_mm placement
    error, compare CLOSED-LOOP tactile force control vs an OPEN-LOOP fixed grip (no feedback,
    flex calibrated once for a nominal part). Reports the % that stayed below the crush limit.
    Honest: run over a WIDE jitter range (not narrowed), so the closed loop is not perfect either."""
    fragile = [k for k, w in WORKPIECES.items() if w.crush_force <= 12.0]
    j = jitter_mm / 1000.0
    cl_crush = ol_crush = tot = 0
    for wk in fragile:
        crush = WORKPIECES[wk].crush_force
        safe = 0.6 * crush
        # calibrate the open-loop fixed flex once, on a nominal (un-jittered) part
        m, meta = build_model(wk, (0.0, 0.0, 0.0))
        c = ForceController(m, meta); c.reset(); c.regulate(safe, 700)
        fixed_flex = float(np.mean([c.flex[f] for f in PRESS_FINGERS]))
        for s in range(n_seeds):
            rng = np.random.default_rng(s * 7 + 13)
            jit = tuple(rng.uniform(-j, j, 3) * np.array([1, 1, 0.6]))
            tot += 1
            m, meta = build_model(wk, jit)
            c = ForceController(m, meta); c.reset(); c.regulate(safe, 700)
            if max(max(t["force"][f] for f in PRESS_FINGERS) for t in c.telemetry) > crush:
                cl_crush += 1
            m, meta = build_model(wk, jit)
            c = ForceController(m, meta); c.reset(); c.open_loop_grip(fixed_flex, 700)
            if max(max(t["force"][f] for f in PRESS_FINGERS) for t in c.telemetry) > crush:
                ol_crush += 1
    return {
        "trials": tot, "jitter_mm": jitter_mm,
        "closed_loop_crush_avoid": round((tot - cl_crush) / max(1, tot), 3),
        "open_loop_crush_avoid": round((tot - ol_crush) / max(1, tot), 3),
        "closed_loop_crushes": cl_crush, "open_loop_crushes": ol_crush,
    }


def run_all(seeds=(0, 1, 2), targets=(3.0, 5.0, 8.0), verbose=True):
    rows = []
    wkeys = list(WORKPIECES.keys())
    fragile_keys = [k for k, w in WORKPIECES.items() if w.crush_force <= 12.0]
    for seed in seeds:
        for wk in wkeys:
            for tg in targets:
                rows.append(task_regulate(wk, tg, seed))
            rows.append(task_track(wk, seed))
            rows.append(task_disturb(wk, 5.0, seed))
        for wk in fragile_keys:
            rows.append(task_fragile(wk, seed))
        if verbose:
            print(f"  [seed {seed}] xong {len([r for r in rows])} trial...")
    summary = summarize(rows)
    # ablation: measured value of the closed loop vs an open-loop fixed grip (wide jitter stress test)
    if verbose:
        print("  [ablation] closed-loop vs open-loop on fragile parts...")
    abl = ablation_open_vs_closed()
    summary["ablation"] = abl
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "benchmark.json"), "w", encoding="utf-8") as fp:
        json.dump({"summary": summary, "trials": rows}, fp, indent=2, ensure_ascii=False)
    _write_csv(rows)
    return summary, rows


def summarize(rows):
    reg = [r for r in rows if r["task"] == "regulate"]
    fra = [r for r in rows if r["task"] == "fragile"]
    trk = [r for r in rows if r["task"] == "track"]
    dis = [r for r in rows if r["task"] == "disturb"]
    def avg(xs):
        xs = [x for x in xs if x is not None]
        return round(float(np.mean(xs)), 3) if xs else None
    return {
        "n_trials": len(rows),
        "regulate_mean_rmse_N": avg([r["rmse_N"] for r in reg]),
        "regulate_mean_settle_s": avg([r["settle_s"] for r in reg]),
        "fragile_crush_avoid_rate": round(sum(r["crush_ok"] for r in fra) / max(1, len(fra)), 3),
        "fragile_min_margin_N": round(min((r["margin_N"] for r in fra), default=0), 2),
        "track_mean_rmse_N": avg([r["mean_track_rmse_N"] for r in trk]),
        "disturb_mean_recovery_s": avg([r["recovery_s"] for r in dis]),
        "disturb_mean_max_dev_N": avg([r["max_dev_N"] for r in dis]),
    }


def _write_csv(rows):
    import csv
    keys = sorted({k for r in rows for k in r.keys()})
    with open(os.path.join(RESULTS_DIR, "benchmark.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})

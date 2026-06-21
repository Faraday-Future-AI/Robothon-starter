"""Quantitative benchmark: run the 17-task console suite, a domain-randomization robustness
sweep of the long-horizon startup mission, and a min-jerk-vs-naive reach ablation."""
from __future__ import annotations
import time
import numpy as np
import mujoco
from . import tasks as T, model as M
from .control import AmazingController


def run_suite():
    return [fn() for fn in T.ALL_TASKS]


def _randomized_scene(rng):
    m, d = M.make_scene()
    # randomize button return spring + control friction (domain randomization)
    for nm, c in M.CONTROLS.items():
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, nm + "_g")
        m.geom_friction[gid, 0] = float(rng.uniform(1.0, 1.6))
        if c["kind"] == "button":
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, nm + "_j")
            m.jnt_stiffness[jid] = float(rng.uniform(180.0, 260.0))
    mujoco.mj_forward(m, d)
    return m, d


def robustness_sweep(n=8, seed=17):
    rng = np.random.default_rng(seed)
    ok = 0
    rows = []
    for _ in range(n):
        m, d = _randomized_scene(rng)
        c = AmazingController(m, d)
        _, good = T._run_mission(c, T.STARTUP)
        ok += good
        rows.append(bool(good))
    return {"trials": n, "success_rate": round(ok / n, 3), "trials_detail": rows,
            "randomized": {"button_spring": [180, 260], "friction": [1.0, 1.6]}}


def ablation_minjerk(targets=((0.29, 0.21), (0.255, 0.225), (0.27, 0.215))):
    """Min-jerk Cartesian shaping vs a naive straight servo-to-IK move, on the same free-space
    waypoints. Reports mean tip error for each — the headline accuracy claim, quantified."""
    def err(c, tg, naive):
        if naive:
            c._drive(c.ik(tg), 800)              # straight to the IK solution, no trajectory shaping
        else:
            c.reach(tg, 0.7, settle=260)         # minimum-jerk quintic interpolation
        return float(np.linalg.norm(c.tip_xz() - np.array(tg))) * 1000
    mj, nv = [], []
    for tg in targets:
        m, d = M.make_scene(); mj.append(err(AmazingController(m, d), tg, False))
        m, d = M.make_scene(); nv.append(err(AmazingController(m, d), tg, True))
    return {"minjerk_mean_mm": round(float(np.mean(mj)), 2), "naive_mean_mm": round(float(np.mean(nv)), 2),
            "minjerk_max_mm": round(float(max(mj)), 2), "naive_max_mm": round(float(max(nv)), 2),
            "targets": list(targets)}


def summarize(results):
    n = sum(1 for r in results if r["passed"])
    return {"total": len(results), "passed": n, "success_rate": round(n / len(results), 3)}


def run_full(verbose=True):
    t0 = time.time()
    results = run_suite()
    summ = summarize(results)
    rob = robustness_sweep()
    abl = ablation_minjerk()
    report = {"suite": results, "summary": summ, "robustness": rob, "ablation": abl,
              "wall_seconds": round(time.time() - t0, 1)}
    if verbose:
        print("\n=== AMAZING BENCHMARK (console operations) ===")
        for r in results:
            print(f"  [{'PASS' if r['passed'] else 'FAIL'}] {r['task']:>3}  {r['name']}")
        print(f"\n  suite: {summ['passed']}/{summ['total']} ({summ['success_rate']*100:.0f}%)")
        print(f"  robustness (randomized spring/friction): {rob['success_rate']*100:.0f}% mission success")
        print(f"  ablation: min-jerk {abl['minjerk_mean_mm']} mm vs naive {abl['naive_mean_mm']} mm (mean reach error)")
        print(f"  wall time: {report['wall_seconds']}s")
    return report

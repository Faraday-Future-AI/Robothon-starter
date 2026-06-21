"""Quantitative benchmark: every game played over N deterministic seeds.

All numbers are measured from the simulation (mj_step / mj_contactForce / body
poses) — nothing is hard-coded. Writes results/benchmark.{json,csv}.
"""
from __future__ import annotations
import csv
import json
import os
import numpy as np

from . import engine

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def run_all(seeds=range(8), games=None, verbose=True):
    games = list(games) if games is not None else engine.GAMES
    rows = []
    for g in games:
        for s in seeds:
            res = engine.run_game(g, int(s))
            rows.append(res)
            if verbose:
                print(f"  [{g:9s} seed {s}] {res.points:3d} pts  {res.detail}")
    summary = summarize(rows, games)
    summary["ablation"] = _ablation(seeds)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "benchmark.json"), "w", encoding="utf-8") as fp:
        json.dump({"summary": summary, "trials": [r.as_dict() for r in rows]},
                  fp, indent=2, ensure_ascii=False)
    _write_csv(rows)
    return summary, rows


def summarize(rows, games):
    per_game = {}
    for g in games:
        gr = [r for r in rows if r.game == g]
        if not gr:
            continue
        per_game[g] = {
            "title": gr[0].title,
            "n_trials": len(gr),
            "success_rate": round(sum(r.success for r in gr) / len(gr), 3),
            "mean_points": round(float(np.mean([r.points for r in gr])), 1),
            "mean_score01": round(float(np.mean([r.score01 for r in gr])), 3),
            "headline": _headline(g, gr),
        }
    all_pts = [r.points for r in rows]
    return {
        "n_games": len(per_game),
        "n_trials": len(rows),
        "overall_mean_points": round(float(np.mean(all_pts)), 1) if all_pts else 0.0,
        "overall_success_rate": round(sum(r.success for r in rows) / max(1, len(rows)), 3),
        "per_game": per_game,
    }


def _headline(game, gr):
    """A short, game-specific measured headline for the README/summary."""
    raw = [r.raw for r in gr]
    if game == "dominoes":
        fr = float(np.mean([x["fraction"] for x in raw]))
        return f"mean {fr*100:.0f}% of the row toppled by one tap"
    if game == "bowling":
        pd = float(np.mean([x["pins_down"] for x in raw]))
        strikes = sum(x["strike"] for x in raw)
        return f"mean {pd:.1f}/10 pins, {strikes}/{len(raw)} strikes"
    if game == "minigolf":
        dd = float(np.mean([x["dist_to_cup_mm"] for x in raw]))
        sank = sum(x["sank"] for x in raw)
        return f"{sank}/{len(raw)} sunk, mean {dd:.0f} mm from the cup"
    if game == "stacking":
        tt = float(np.mean([x["tower_tiers"] for x in raw]))
        gf = float(np.mean([x.get("peak_grip_N", 0) for x in raw]))
        return f"mean tower {tt:.1f} tiles, grip {gf:.1f} N (tactile)"
    return ""


def _ablation(seeds, games=("minigolf", "stacking")):
    """Closed-loop (measured feedback) vs open-loop (blind) on the same seeds, to show
    the measured control is earned — the pattern the strongest entries report."""
    out = {}
    for g in games:
        mod = engine.load(g)
        cl, ol = [], []
        for s in seeds:
            for flag, acc in ((False, cl), (True, ol)):
                _model, robot, ctx = mod.build(int(s))
                raw = mod.play(robot, ctx, open_loop=flag)
                _s01, ok, _detail = mod.score(raw)
                acc.append(bool(ok))
        out[g] = {"closed_loop_success": round(sum(cl) / len(cl), 3),
                  "open_loop_success": round(sum(ol) / len(ol), 3)}
    out["note"] = "closed-loop = measured feedback (visual-servo / aim-at-cup); open-loop = blind"
    return out


def _write_csv(rows):
    keys = ["game", "title", "seed", "points", "score01", "success", "detail"]
    with open(os.path.join(RESULTS_DIR, "benchmark.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=keys)
        w.writeheader()
        for r in rows:
            d = r.as_dict()
            w.writerow({k: d[k] for k in keys})

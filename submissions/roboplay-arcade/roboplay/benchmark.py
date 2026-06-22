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
    ablation, ablation_trials = _ablation(seeds, rows)
    summary["ablation"] = ablation
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "benchmark.json"), "w", encoding="utf-8") as fp:
        json.dump({"summary": summary, "trials": [r.as_dict() for r in rows],
                   "ablation_trials": ablation_trials},
                  fp, indent=2, ensure_ascii=False)
    _write_csv(rows)
    return summary, rows


def summarize(rows, games):
    per_game = {}
    for g in games:
        gr = [r for r in rows if r.game == g]
        if not gr:
            continue
        pts = [r.points for r in gr]
        sc = [r.score01 for r in gr]
        per_game[g] = {
            "title": gr[0].title,
            "n_trials": len(gr),
            "success_rate": round(sum(r.success for r in gr) / len(gr), 3),
            "mean_points": round(float(np.mean(pts)), 1),
            "std_points": round(float(np.std(pts)), 1),          # spread across seeds (not flat)
            "mean_score01": round(float(np.mean(sc)), 3),
            "std_score01": round(float(np.std(sc)), 3),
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
        clean = sum(x["cascade_clean"] for x in raw)
        fr = float(np.mean([x["fraction"] for x in raw]))
        return f"{clean}/{len(raw)} clean cascades, mean {fr*100:.0f}% of the row toppled"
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
    if game == "eggcrane":
        intact = sum(not x["cracked"] for x in raw)
        pk = float(np.mean([x["peak_grip_N"] for x in raw]))
        bud = raw[0]["force_budget_N"]
        return f"{intact}/{len(raw)} handled intact, peak {pk:.1f} N (< {bud:.1f} N budget)"
    return ""


# Per-ablation game: (the measured observable the loop closes on, the headline metric key,
# whether the headline is the success-rate or the mean of that metric).
_ABL = {
    "eggcrane": ("contact force", "peak_grip_N", "success"),
    "minigolf": ("ball->cup aim", "dist_to_cup_mm", "success"),
    "stacking": ("visual-servo placement", "tower_tiers", "success"),
    "bowling":  ("pin-centroid aim", "pins_down", "mean_metric"),
}


def _ablation(seeds, rows):
    """Closed-loop (the game's measured-feedback controller) vs open-loop (same task, that
    feedback removed), on the SAME seeds. Closed-loop results are taken from the committed main
    benchmark trials; the open-loop arm is run here and EVERY per-seed open-loop trial is
    returned so a reader can count the X/N themselves — no headline rests on an uncommitted run.

    Only games with a genuine, non-strawman feedback signal are ablated: eggcrane (force),
    minigolf + bowling (aim), stacking (placement). Dominoes is intentionally excluded — its
    cascade is robust to how the first piece is tipped, so a closed-vs-open gap would be
    manufactured; it still closes its own loop on measured tilt for consistent tipping."""
    seeds = [int(s) for s in seeds]
    closed_by = {(r.game, r.seed): r for r in rows}
    out, trials = {}, []
    for g, (observable, mkey, headline) in _ABL.items():
        mod = engine.load(g)
        per_seed = []
        for s in seeds:
            cr = closed_by.get((g, s))
            row = {"seed": s,
                   "closed_success": bool(cr.success) if cr else None,
                   "closed_metric": (cr.raw.get(mkey) if cr else None)}
            _m, robot, ctx = mod.build(s)
            raw = mod.play(robot, ctx, open_loop=True)
            s01, ok, _det = mod.score(raw)
            row["open_success"] = bool(ok)
            row["open_metric"] = raw.get(mkey)
            per_seed.append(row)
            trials.append({"game": g, "seed": s, "mode": "open_loop",
                           "success": bool(ok), "score01": round(float(s01), 3),
                           mkey: raw.get(mkey)})
        n = len(per_seed)
        cm = [r["closed_metric"] for r in per_seed if r["closed_metric"] is not None]
        om = [r["open_metric"] for r in per_seed if r["open_metric"] is not None]
        out[g] = {
            "feedback_type": observable,
            "headline_metric": headline,
            "metric_key": mkey,
            "n": n,
            "closed_loop_success": round(sum(1 for r in per_seed if r["closed_success"]) / n, 3),
            "open_loop_success": round(sum(1 for r in per_seed if r["open_success"]) / n, 3),
            "closed_mean_metric": round(float(np.mean(cm)), 2) if cm else None,
            "open_mean_metric": round(float(np.mean(om)), 2) if om else None,
            "per_seed": per_seed,
        }
    out["note"] = ("closed-loop = the game's measured-feedback controller; open-loop = the same "
                   "task with that feedback removed (blind), same seeds. Feedback closed on: "
                   "eggcrane=contact FORCE, minigolf/bowling=AIM, stacking=visual-servo PLACEMENT. "
                   "Headline metric is success-rate except bowling (mean pins). Every per-seed "
                   "open-loop trial is committed in benchmark.json['ablation_trials'].")
    return out, trials


def _write_csv(rows):
    keys = ["game", "title", "seed", "points", "score01", "success", "detail"]
    with open(os.path.join(RESULTS_DIR, "benchmark.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=keys)
        w.writeheader()
        for r in rows:
            d = r.as_dict()
            w.writerow({k: d[k] for k in keys})

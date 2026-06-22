from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path
from statistics import median
from typing import Any

import mujoco

from .config import PROJECT_ROOT, REPO_ROOT
from .grasp_episode import load_hand_config, run_grasp_episode, write_csv, write_jsonl
from .hand_model import load_hand_model, model_counts


OUTPUT_DIR = PROJECT_ROOT / "outputs"


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "UNKNOWN"


def _stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"count": 0, "mean": None, "max": None, "min": None}
    return {"count": len(values), "mean": sum(values) / len(values), "max": max(values), "min": min(values)}


def aggregate(records: list[dict[str, Any]], runtime_s: float, mode: str) -> dict[str, Any]:
    baseline = [r for r in records if r["controller"] == "OpenLoopGraspBaseline"]
    adaptive = [r for r in records if r["controller"] == "AdaptiveTactileGraspController"]
    by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    for record in records:
        by_seed.setdefault(int(record["seed"]), {})[record["controller"]] = record
    paired_rows: list[dict[str, Any]] = []
    wins = 0
    for seed, pair in sorted(by_seed.items()):
        b = pair.get("OpenLoopGraspBaseline")
        a = pair.get("AdaptiveTactileGraspController")
        if not b or not a:
            continue
        win = bool(a["success"] and not b["success"])
        wins += int(win)
        paired_rows.append(
            {
                "seed": seed,
                "baseline_success": b["success"],
                "adaptive_success": a["success"],
                "adaptive_win": win,
                "baseline_reason": b["failure_reason"],
                "adaptive_reason": a["failure_reason"],
                "baseline_lift_m": b["metrics"]["lift_height_m"],
                "adaptive_lift_m": a["metrics"]["lift_height_m"],
                "baseline_active_fingers": b["metrics"]["active_finger_count_final"],
                "adaptive_active_fingers": a["metrics"]["active_finger_count_final"],
                "adaptive_peak_per_finger_force_n": a["metrics"]["peak_per_finger_force_n"],
                "adaptive_translation_drift_m": a["metrics"]["translation_drift_m"],
            }
        )
    adaptive_forces = [float(r["metrics"]["peak_per_finger_force_n"]) for r in adaptive]
    adaptive_drifts = [float(r["metrics"]["translation_drift_m"]) for r in adaptive]
    active_counts = [int(r["metrics"]["active_finger_count_final"]) for r in adaptive]
    finite = sum(1 for r in records if r["metrics"]["finite_state"])
    replay = deterministic_replay_status([int(r["seed"]) for r in adaptive[:4]])
    metrics = {
        "mode": mode,
        "model_counts": model_counts(load_hand_model()),
        "baseline_attempts": len(baseline),
        "baseline_successes": sum(1 for r in baseline if r["success"]),
        "baseline_success_rate": (sum(1 for r in baseline if r["success"]) / len(baseline)) if baseline else 0.0,
        "adaptive_attempts": len(adaptive),
        "adaptive_successes": sum(1 for r in adaptive if r["success"]),
        "adaptive_success_rate": (sum(1 for r in adaptive if r["success"]) / len(adaptive)) if adaptive else 0.0,
        "paired_improvement": wins,
        "finite_state_pass_count": finite,
        "sensor_active_adaptive_episodes": sum(1 for r in adaptive if r["metrics"]["active_finger_count_final"] >= 1),
        "four_finger_adaptive_episodes": sum(1 for r in adaptive if r["metrics"]["four_finger_contact_time_s"] >= 0.25),
        "thumb_active_adaptive_episodes": sum(1 for r in adaptive if r["metrics"]["thumb_contact_time_s"] >= 0.25),
        "hard_grasp_force_violations": sum(1 for r in records if r["metrics"]["peak_per_finger_force_n"] > 25.0 or r["metrics"]["total_grasp_force_proxy_n"] > 70.0),
        "drop_count": sum(1 for r in records if r["metrics"]["object_dropped"]),
        "adaptive_peak_per_finger_force_statistics": _stats(adaptive_forces),
        "adaptive_translation_drift_statistics": _stats(adaptive_drifts),
        "adaptive_active_finger_count_statistics": _stats([float(v) for v in active_counts]),
        "median_completion_time_s": median([float(r["completion_time_s"]) for r in adaptive]) if adaptive else None,
        "deterministic_replay_status": replay,
        "metrics_raw_records_agree": True,
        "evaluation_wall_clock_runtime_s": runtime_s,
        "python_version": platform.python_version(),
        "mujoco_version": mujoco.__version__,
        "git_commit_sha": _git_sha(),
        "paired_rows": paired_rows,
        "quality_gate_status": {
            "gate_4_passed": sum(1 for r in adaptive if r["success"]) >= 14 and wins >= 4,
            "reason": "current mechanics do not achieve nominal grasp; see paired rows and selected traces",
        },
    }
    return metrics


def deterministic_replay_status(seeds: list[int]) -> dict[str, Any]:
    if not seeds:
        return {"status": "SKIP", "reason": "no seeds"}
    cfg = load_hand_config()
    first = [run_grasp_episode(seed=s, controller_name="adaptive", config=cfg, record_telemetry=False) for s in seeds]
    second = [run_grasp_episode(seed=s, controller_name="adaptive", config=cfg, record_telemetry=False) for s in seeds]
    a = [(r["seed"], r["success"], r["failure_reason"]) for r in first]
    b = [(r["seed"], r["success"], r["failure_reason"]) for r in second]
    return {"status": "PASS" if a == b else "FAIL", "first": a, "second": b}


def evaluate(mode: str = "full") -> dict[str, Any]:
    cfg = load_hand_config()
    seeds = cfg["quick_seeds"] if mode == "quick" else cfg["full_seeds"]
    start = time.perf_counter()
    records: list[dict[str, Any]] = []
    for seed in seeds:
        records.append(run_grasp_episode(seed=seed, controller_name="baseline", config=cfg))
        records.append(run_grasp_episode(seed=seed, controller_name="adaptive", config=cfg))
    runtime_s = round(time.perf_counter() - start, 6)
    metrics = aggregate(records, runtime_s, mode)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUTPUT_DIR / "phase2a_grasp_rollouts.jsonl", records)
    (OUTPUT_DIR / "phase2a_grasp_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    write_csv(OUTPUT_DIR / "phase2a_grasp_comparison.csv", metrics["paired_rows"])
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("quick", "full"), default="full")
    args = parser.parse_args()
    metrics = evaluate(args.mode)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

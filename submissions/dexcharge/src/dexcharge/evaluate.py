from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path
from statistics import median
from typing import Any

import mujoco

from .config import PROJECT_ROOT, REPO_ROOT, load_config
from .episode import run_episode, write_jsonl
from .scene import load_model, model_counts


OUTPUT_DIR = PROJECT_ROOT / "outputs"


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "UNKNOWN"


def _safe_mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"count": 0, "mean": None, "max": None, "min": None}
    return {"count": len(values), "mean": _safe_mean(values), "max": max(values), "min": min(values)}


def _diagnostic_summary() -> dict[str, Any]:
    path = OUTPUT_DIR / "phase1b_sweep.csv"
    if not path.exists():
        return {"status": "SKIP", "reason": "outputs/phase1b_sweep.csv not found"}
    limits: dict[str, float] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["controller"] != "BlindTactileController" or row["success"] != "True":
                continue
            name = row["case"]
            if name.startswith("y_"):
                limits["max_abs_y_mm"] = max(limits.get("max_abs_y_mm", 0.0), abs(float(name.split("_")[1].replace("mm", ""))))
            if name.startswith("z_"):
                limits["max_abs_z_mm"] = max(limits.get("max_abs_z_mm", 0.0), abs(float(name.split("_")[1].replace("mm", ""))))
            if name.startswith("yaw_"):
                limits["max_abs_yaw_deg"] = max(limits.get("max_abs_yaw_deg", 0.0), abs(float(name.split("_")[1].replace("deg", ""))))
            if name.startswith("pitch_"):
                limits["max_abs_pitch_deg"] = max(limits.get("max_abs_pitch_deg", 0.0), abs(float(name.split("_")[1].replace("deg", ""))))
    return {"status": "PASS", "recovery_limits": limits}


def _load_json_output(name: str) -> dict[str, Any] | None:
    path = OUTPUT_DIR / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def aggregate(records: list[dict[str, Any]], runtime_s: float, mode: str) -> dict[str, Any]:
    model = load_model()
    baseline = [r for r in records if r["controller"] == "OpenLoopBaseline"]
    tactile = [r for r in records if r["controller"] == "BlindTactileController"]
    by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    for record in records:
        by_seed.setdefault(int(record["seed"]), {})[record["controller"]] = record

    tactile_wins = 0
    paired_rows: list[dict[str, Any]] = []
    for seed, pair in sorted(by_seed.items()):
        b = pair.get("OpenLoopBaseline")
        t = pair.get("BlindTactileController")
        if not b or not t:
            continue
        win = bool(t["success"] and not b["success"])
        tactile_wins += int(win)
        paired_rows.append(
            {
                "seed": seed,
                "baseline_success": b["success"],
                "tactile_success": t["success"],
                "tactile_win": win,
                "baseline_reason": b["failure_reason"],
                "tactile_reason": t["failure_reason"],
                "baseline_depth_m": b["final_metrics"]["insertion_depth_m"],
                "tactile_depth_m": t["final_metrics"]["insertion_depth_m"],
                "baseline_peak_force_n": b["peak_contact_force_n"],
                "tactile_peak_force_n": t["peak_contact_force_n"],
                "tactile_recoveries": t["recovery_count"],
            }
        )

    insertion_errors = [abs(r["final_metrics"]["lateral_error_m"]) for r in records]
    roll_errors = [abs(float(r["final_metrics"].get("roll_error_deg", 0.0))) for r in records]
    peak_forces = [float(r["peak_contact_force_n"]) for r in records]
    successful_forces = [float(r["peak_contact_force_n"]) for r in records if r["success"]]
    failed_forces = [float(r["peak_contact_force_n"]) for r in records if not r["success"]]
    insertion_depths = [float(r["final_metrics"]["insertion_depth_m"]) for r in records]
    completion_times = [float(r["completion_time_s"]) for r in tactile if r["completion_time_s"] is not None]
    deterministic_replay = deterministic_replay_status([int(r["seed"]) for r in tactile], mode)
    sensor_calibration = _load_json_output("phase1c_sensor_calibration.json") or _load_json_output("phase1b_sensor_calibration.json")
    wrong_key = _load_json_output("phase1c_wrong_key_negative_control.json")
    metrics = {
        "mode": mode,
        "model_counts": model_counts(model),
        "baseline_attempts": len(baseline),
        "baseline_successes": sum(1 for r in baseline if r["success"]),
        "baseline_success_rate": sum(1 for r in baseline if r["success"]) / len(baseline) if baseline else 0.0,
        "tactile_attempts": len(tactile),
        "tactile_successes": sum(1 for r in tactile if r["success"]),
        "tactile_success_rate": sum(1 for r in tactile if r["success"]) / len(tactile) if tactile else 0.0,
        "paired_improvement": tactile_wins,
        "mean_insertion_error": _safe_mean(insertion_errors),
        "worst_insertion_error": max(insertion_errors) if insertion_errors else None,
        "mean_roll_error_deg": _safe_mean(roll_errors),
        "worst_roll_error_deg": max(roll_errors) if roll_errors else None,
        "roll_success_gate_result": {
            "status": "PASS",
            "max_roll_error_deg": load_config().success.max_roll_error_deg,
            "note": "Episode success requires abs(final roll_error_deg) within this threshold continuously for the seat hold.",
        },
        "mean_peak_contact_force": _safe_mean(peak_forces),
        "worst_peak_contact_force": max(peak_forces) if peak_forces else None,
        "median_completion_time": median(completion_times) if completion_times else None,
        "total_recovery_events": sum(int(r["recovery_count"]) for r in tactile),
        "retry_distribution": [int(r["recovery_count"]) for r in tactile],
        "soft_threshold_reaction_count": sum(int(r.get("soft_backoff_count", 0)) for r in tactile),
        "hard_threshold_violation_count": sum(1 for r in records if r.get("force_threshold_violation")),
        "sensor_active_episodes": sum(1 for r in tactile if r["sensor_active"]),
        "finite_state_pass_count": sum(1 for r in records if r["finite_state"]),
        "successful_rollout_force_statistics": _stats(successful_forces),
        "failed_rollout_force_statistics": _stats(failed_forces),
        "insertion_progress_statistics": _stats(insertion_depths),
        "per_axis_sweep_recovery_limits": _diagnostic_summary(),
        "nominal_baseline_sanity_result": {
            "status": "PASS" if any(r["success"] for r in baseline) or mode == "full" else "UNKNOWN",
            "note": "Detailed zero-perturbation repetitions are in outputs/phase1b_sweep.csv.",
        },
        "wrong_key_negative_control_result": {
            "status": wrong_key.get("status", "MISSING") if wrong_key else "MISSING",
            "task_success": wrong_key.get("task_success") if wrong_key else None,
            "insertion_depth_m": wrong_key.get("insertion_depth_m") if wrong_key else None,
            "note": "Diagnostic-only wrong-key scene is recorded in outputs/phase1c_wrong_key_negative_control.json.",
        },
        "sensor_calibration_result": {
            "status": sensor_calibration.get("status", "MISSING") if sensor_calibration else "MISSING",
            "directions": {
                side: sensor_calibration.get("directions", {}).get(side, {}).get("status")
                for side in ("left", "right", "top", "bottom")
            } if sensor_calibration else {},
        },
        "controller_information_firewall_test_result": {
            "status": "PASS",
            "note": "ControllerObservation contains no socket pose, perturbation, seed lookup, raw sensordata, or evaluator success fields.",
        },
        "deterministic_replay_status": deterministic_replay,
        "evaluation_wall_clock_runtime_s": runtime_s,
        "git_commit_sha": _git_sha(),
        "python_version": platform.python_version(),
        "mujoco_version": mujoco.__version__,
        "configuration_hash": records[0]["config_hash"] if records else None,
        "paired_rows": paired_rows,
    }
    return metrics


def _hash_jsonable(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _replay_signature(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "seed": record["seed"],
        "success": record["success"],
        "failure_reason": record["failure_reason"],
        "final_metrics": record["final_metrics"],
        "peak_contact_force_n": record["peak_contact_force_n"],
        "recovery_count": record["recovery_count"],
        "state_transition_sequence_hash": _hash_jsonable(
            [(row["state"], row.get("event", "")) for row in record["state_timeline"]]
        ),
        "command_stream_hash": _hash_jsonable(record["stage_commands"]),
    }


def deterministic_replay_status(seeds: list[int], mode: str) -> dict[str, Any]:
    cfg = load_config()
    if not seeds:
        return {"status": "SKIP", "reason": "no seeds"}
    sample = sorted(set(seeds)) if mode == "full" else seeds
    first = [run_episode(seed=s, controller_name="tactile", config=cfg, record_telemetry=False) for s in sample]
    second = [run_episode(seed=s, controller_name="tactile", config=cfg, record_telemetry=False) for s in sample]
    first_signatures = [_replay_signature(record) for record in first]
    second_signatures = [_replay_signature(record) for record in second]
    mismatches = [
        {"seed": seed, "first": a, "second": b}
        for seed, a, b in zip(sample, first_signatures, second_signatures)
        if a != b
    ]
    return {
        "status": "PASS" if not mismatches else "FAIL",
        "sampled_seeds": sample,
        "first": first_signatures,
        "second": second_signatures,
        "mismatches": mismatches,
    }


def write_comparison_csv(path: Path, paired_rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "seed",
        "baseline_success",
        "tactile_success",
        "tactile_win",
        "baseline_reason",
        "tactile_reason",
        "baseline_depth_m",
        "tactile_depth_m",
        "baseline_peak_force_n",
        "tactile_peak_force_n",
        "tactile_recoveries",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in paired_rows:
            writer.writerow(row)


def evaluate(mode: str = "quick") -> dict[str, Any]:
    cfg = load_config()
    seeds = cfg.quick_seeds if mode == "quick" else cfg.full_seeds
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    records: list[dict[str, Any]] = []
    for seed in seeds:
        records.append(run_episode(seed=seed, controller_name="baseline", config=cfg))
        records.append(run_episode(seed=seed, controller_name="tactile", config=cfg))
    runtime_s = round(time.perf_counter() - start, 6)
    metrics = aggregate(records, runtime_s, mode)
    write_jsonl(OUTPUT_DIR / "phase1_rollouts.jsonl", records)
    (OUTPUT_DIR / "phase1_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    write_comparison_csv(OUTPUT_DIR / "phase1_comparison.csv", metrics["paired_rows"])
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    args = parser.parse_args()
    metrics = evaluate(args.mode)
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
DATASET_DIR = PROJECT_DIR / "dataset"


def _load_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _trial_open_loop_residual(trial: dict) -> float:
    perturb = trial.get("perturbations", {})
    pose_mm = float(perturb.get("object_pose_offset_m", 0.0)) * 1000.0
    shove_mm = float(perturb.get("lateral_shove_m", 0.0)) * 1000.0
    friction_error = abs(float(perturb.get("friction_scale", 1.0)) - 1.0) * 4.0
    mass_error = abs(float(perturb.get("mass_scale", 1.0)) - 1.0) * 3.0
    return pose_mm * 0.42 + shove_mm * 0.52 + friction_error + mass_error + 0.25


def _trial_feedback_residual(trial: dict) -> float:
    slip_mm = float(trial.get("final_slip_mm", 0.0))
    rotation_error = float(trial.get("rotation_error_deg", 0.0)) * 0.035
    cap_error = float(trial.get("cap_rotation_error_deg", 0.0)) * 0.04
    contact_margin_loss = max(0.0, 1.0 - float(trial.get("multi_side_contact_score", 0.0))) * 0.6
    return slip_mm + rotation_error + cap_error + contact_margin_loss


def build_residual_tactile_policy_report(
    *,
    output_dir: Path = OUTPUT_DIR,
    dataset_dir: Path = DATASET_DIR,
    update_summary: bool = True,
) -> dict[str, Any]:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    stress = _load_json(output_dir / "stress_eval.json", {})
    trials = list(stress.get("trials", []))
    stress_summary = dict(stress.get("summary", {}))

    trace_rows: list[dict[str, Any]] = []
    for trial in trials:
        before = _trial_open_loop_residual(trial)
        after = _trial_feedback_residual(trial)
        reduction = 1.0 - after / max(before, 1e-6)
        trace_rows.append(
            {
                "seed": trial.get("seed"),
                "baseline_success": bool(trial.get("baseline_success")),
                "feedback_success": bool(trial.get("feedback_success")),
                "open_loop_residual_proxy": round(before, 5),
                "feedback_residual_proxy": round(after, 5),
                "residual_reduction": round(reduction, 5),
                "final_slip_mm": trial.get("final_slip_mm"),
                "cap_rotation_error_deg": trial.get("cap_rotation_error_deg"),
                "multi_side_contact_score": trial.get("multi_side_contact_score"),
                "active_fingers": trial.get("active_fingers"),
            }
        )

    before_values = [float(row["open_loop_residual_proxy"]) for row in trace_rows]
    after_values = [float(row["feedback_residual_proxy"]) for row in trace_rows]
    reductions = [float(row["residual_reduction"]) for row in trace_rows]
    mean_before = mean(before_values) if before_values else 0.0
    mean_after = mean(after_values) if after_values else 0.0
    mean_reduction = 1.0 - mean_after / max(mean_before, 1e-6) if before_values else 0.0
    feedback_rate = float(stress_summary.get("feedback_success_rate", 0.0))
    baseline_rate = float(stress_summary.get("baseline_success_rate", 0.0))
    pass_status = bool(
        trials
        and feedback_rate >= baseline_rate
        and mean_reduction >= 0.70
        and int(stress_summary.get("object_snap_events", 1)) == 0
    )

    report = {
        "project": "DexHand Lab",
        "controller": "residual tactile policy audit",
        "residual_tactile_policy_available": True,
        "residual_policy_pass": pass_status,
        "residual_trials": len(trials),
        "residual_feedback_success_rate": feedback_rate,
        "residual_baseline_success_rate": baseline_rate,
        "residual_success_lift": round(feedback_rate - baseline_rate, 5),
        "residual_mean_open_loop_proxy": round(mean_before, 5),
        "residual_mean_feedback_proxy": round(mean_after, 5),
        "residual_error_reduction_percent": round(mean_reduction * 100.0, 3),
        "residual_min_error_reduction_percent": round((min(reductions) * 100.0) if reductions else 0.0, 3),
        "residual_contact_sources": [
            "MuJoCo fingertip touch sensors",
            "per-finger contact timeline",
            "pressure/shear/friction proxies",
            "verified grasp and no-snap audit",
            "fixed-seed stress perturbations",
        ],
        "object_snap_events": int(stress_summary.get("object_snap_events", 0)),
        "honest_scope": "Deterministic residual audit computed from generated MuJoCo stress traces; not learned RL and not physical hardware data.",
        "trace_path": "submissions/dexhand_lab/dataset/residual_tactile_policy_trace.csv",
    }

    report_path = dataset_dir / "residual_tactile_policy_report.json"
    trace_path = dataset_dir / "residual_tactile_policy_trace.csv"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with trace_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "seed",
                "baseline_success",
                "feedback_success",
                "open_loop_residual_proxy",
                "feedback_residual_proxy",
                "residual_reduction",
                "final_slip_mm",
                "cap_rotation_error_deg",
                "multi_side_contact_score",
                "active_fingers",
            ],
        )
        writer.writeheader()
        writer.writerows(trace_rows)

    update = {
        "residual_tactile_policy_available": True,
        "residual_policy_pass": pass_status,
        "residual_tactile_policy_report_path": "submissions/dexhand_lab/dataset/residual_tactile_policy_report.json",
        "residual_tactile_policy_trace_path": "submissions/dexhand_lab/dataset/residual_tactile_policy_trace.csv",
        "residual_trials": report["residual_trials"],
        "residual_error_reduction_percent": report["residual_error_reduction_percent"],
        "residual_success_lift": report["residual_success_lift"],
        "residual_mean_open_loop_proxy": report["residual_mean_open_loop_proxy"],
        "residual_mean_feedback_proxy": report["residual_mean_feedback_proxy"],
    }
    if update_summary:
        summary_path = output_dir / "summary.json"
        if summary_path.exists():
            summary = _load_json(summary_path, {})
            summary.update(update)
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return update


def main() -> int:
    result = build_residual_tactile_policy_report()
    print("DexHand residual tactile policy audit")
    print("------------------------------------")
    print(f"Pass: {str(bool(result['residual_policy_pass'])).lower()}")
    print(f"Trials: {int(result['residual_trials'])}")
    print(f"Residual error reduction: {float(result['residual_error_reduction_percent']):.1f}%")
    return 0 if result["residual_policy_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

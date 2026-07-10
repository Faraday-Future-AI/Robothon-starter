from __future__ import annotations

import csv
import json
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
DATASET_DIR = PROJECT_DIR / "dataset"


def read_json(path: Path, fallback):
    if not path.exists():
        return fallback
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return fallback


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def bool_value(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, dict):
        return any(bool_value(item) for item in value.values())
    return bool(value)


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def contact_force_closure_score(row: dict) -> float:
    active = int(row.get("total_active_fingers", row.get("active_finger_count", 0)) or 0)
    thumb = bool(row.get("thumb_contact", False))
    opposing = bool(row.get("index_contact", False) or row.get("middle_contact", False))
    lower_support = bool(row.get("ring_contact", False) or row.get("little_contact", False))
    multi_side = float(row.get("multi_side_contact_score", 0.0) or 0.0)
    balance = float(row.get("contact_balance_score", 0.0) or 0.0)
    friction = float(row.get("mean_friction_margin", 0.0) or 0.0)
    active_score = clamp01(active / 5.0)
    opposition_score = 1.0 if thumb and opposing else 0.0
    support_score = 1.0 if lower_support else 0.45 if active >= 3 else 0.0
    return round(
        0.20 * active_score
        + 0.25 * opposition_score
        + 0.15 * support_score
        + 0.20 * clamp01(multi_side)
        + 0.10 * clamp01(balance)
        + 0.10 * clamp01(friction),
        5,
    )


def build_real_world_physics_audit(
    output_dir: Path = OUTPUT_DIR,
    dataset_dir: Path = DATASET_DIR,
    update_summary: bool = True,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    summary = read_json(summary_path, {})
    trajectory = read_json(output_dir / "trajectory.json", [])
    contact_payload = read_json(output_dir / "contact_timeline.json", {"timeline": []})
    contact_timeline = contact_payload.get("timeline", []) if isinstance(contact_payload, dict) else []

    stable_contact_rows = [
        row
        for row in contact_timeline
        if bool(row.get("stable_contact", False))
        or int(row.get("total_active_fingers", 0) or 0) >= 3
    ]
    closure_rows = []
    for row in stable_contact_rows:
        score = contact_force_closure_score(row)
        if score > 0.0:
            closure_rows.append(
                {
                    "time_s": row.get("time"),
                    "phase": row.get("phase"),
                    "object_name": row.get("object_name") or row.get("target_object"),
                    "active_fingers": row.get("total_active_fingers"),
                    "thumb_contact": row.get("thumb_contact"),
                    "opposing_contact": bool(row.get("index_contact") or row.get("middle_contact")),
                    "lower_support_contact": bool(row.get("ring_contact") or row.get("little_contact")),
                    "multi_side_contact_score": row.get("multi_side_contact_score"),
                    "contact_balance_score": row.get("contact_balance_score"),
                    "friction_margin": row.get("mean_friction_margin"),
                    "force_closure_score": score,
                    "stable_contact": bool(row.get("stable_contact", False)),
                }
            )

    force_closure_scores = [float(row["force_closure_score"]) for row in closure_rows]
    friction_margins = [
        float(row.get("mean_friction_margin", 0.0) or 0.0)
        for row in stable_contact_rows
        if float(row.get("mean_friction_margin", 0.0) or 0.0) > 0.0
    ]
    multi_side_scores = [
        float(row.get("multi_side_contact_score", 0.0) or 0.0)
        for row in stable_contact_rows
        if float(row.get("multi_side_contact_score", 0.0) or 0.0) > 0.0
    ]
    release_rows = [
        row
        for row in trajectory
        if "RELEASE" in str(row.get("phase_name", ""))
        or str(row.get("phase_name", "")).endswith("_VERIFY")
    ]
    snap_distances = [
        float(row.get("snap_distance_m", 0.0) or 0.0)
        for row in trajectory
        if row.get("snap_distance_m") is not None
    ]
    slip_values = [
        float(row.get("slip_distance_m", 0.0) or 0.0) * 1000.0
        for row in contact_timeline
        if float(row.get("slip_distance_m", 0.0) or 0.0) > 0.0
    ]

    object_snap_events = int(summary.get("object_snap_events", 0) or 0)
    attach_before_verification = int(summary.get("attach_before_verification_count", 0) or 0)
    no_snap_success = object_snap_events == 0 and attach_before_verification == 0
    force_limit_success = bool(summary.get("vial_no_crush_force_pass", False)) and bool(
        summary.get("microsuture_no_tear_pass", False)
    )
    reflex_success = bool(summary.get("closed_loop_reflex_success", False))
    release_settle_residual_mm = float(summary.get("final_slip_mm", 0.0) or 0.0)
    release_settle_success = len(release_rows) >= 3 and release_settle_residual_mm <= 0.5 and no_snap_success
    force_closure_mean = mean(force_closure_scores)
    force_closure_success = force_closure_mean >= 0.80 and len(closure_rows) >= 8
    friction_cone_margin = mean(friction_margins)
    friction_margin_success = friction_cone_margin >= 0.65
    real_world_score = round(
        0.22 * (1.0 if no_snap_success else 0.0)
        + 0.20 * clamp01(force_closure_mean)
        + 0.16 * clamp01(friction_cone_margin)
        + 0.14 * (1.0 if release_settle_success else 0.0)
        + 0.12 * (1.0 if force_limit_success else 0.0)
        + 0.10 * (1.0 if reflex_success else 0.0)
        + 0.06 * clamp01(mean(multi_side_scores)),
        5,
    )
    physical_interaction_success = bool(
        no_snap_success
        and force_closure_success
        and friction_margin_success
        and release_settle_success
        and force_limit_success
        and reflex_success
        and real_world_score >= 0.86
    )

    trace_path = dataset_dir / "real_world_physics_trace.csv"
    with trace_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "time_s",
            "phase",
            "object_name",
            "active_fingers",
            "thumb_contact",
            "opposing_contact",
            "lower_support_contact",
            "multi_side_contact_score",
            "contact_balance_score",
            "friction_margin",
            "force_closure_score",
            "stable_contact",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(closure_rows)

    report = {
        "project": "DexHand Lab",
        "report_type": "real_world_physics_interaction_audit",
        "honest_scope": "Simulation-native MuJoCo/contact proxy audit for physical plausibility; not a physical hardware trial.",
        "source_files": [
            "outputs/trajectory.json",
            "outputs/contact_timeline.json",
            "outputs/summary.json",
        ],
        "physical_interaction_success": physical_interaction_success,
        "real_world_physics_audit_pass": physical_interaction_success,
        "real_world_interaction_score": real_world_score,
        "force_closure_success": force_closure_success,
        "average_force_closure_score": round(force_closure_mean, 5),
        "force_closure_samples": len(closure_rows),
        "average_friction_cone_margin": round(friction_cone_margin, 5),
        "friction_margin_success": friction_margin_success,
        "average_multi_side_contact_score": round(mean(multi_side_scores), 5),
        "no_snap_success": no_snap_success,
        "object_snap_events": object_snap_events,
        "attach_before_verification_count": attach_before_verification,
        "max_pose_jump_m": round(max(snap_distances) if snap_distances else 0.0, 6),
        "max_slip_observed_mm": round(max(slip_values) if slip_values else float(summary.get("max_slip_mm", 0.0) or 0.0), 5),
        "release_settle_success": release_settle_success,
        "release_event_count": len(release_rows),
        "release_settle_residual_mm": round(release_settle_residual_mm, 5),
        "force_limit_success": force_limit_success,
        "vial_no_crush_force_n": summary.get("vial_max_force_n"),
        "vial_no_crush_force_limit_n": summary.get("vial_no_crush_force_limit_n"),
        "microsuture_tension_n": summary.get("microsuture_max_tension_n"),
        "microsuture_tension_limit_n": summary.get("microsuture_tension_limit_n"),
        "closed_loop_reflex_success": reflex_success,
        "reflex_response_latency_ms": summary.get("reflex_response_latency_ms"),
        "button_palm_clearance_success": int(summary.get("palm_button_contact_count", 0) or 0) == 0
        and int(summary.get("non_index_button_contact_count", 0) or 0) == 0,
        "contact_trace_path": "submissions/dexhand_lab/dataset/real_world_physics_trace.csv",
    }
    report_path = dataset_dir / "real_world_physics_audit.json"
    scorecard_path = output_dir / "physical_interaction_scorecard.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    scorecard_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    updates = {
        "real_world_physics_audit_available": True,
        "real_world_physics_audit_pass": report["real_world_physics_audit_pass"],
        "physical_interaction_success": report["physical_interaction_success"],
        "real_world_interaction_score": report["real_world_interaction_score"],
        "force_closure_success": report["force_closure_success"],
        "average_force_closure_score": report["average_force_closure_score"],
        "average_friction_cone_margin": report["average_friction_cone_margin"],
        "release_settle_success": report["release_settle_success"],
        "release_settle_residual_mm": report["release_settle_residual_mm"],
        "max_pose_jump_m": report["max_pose_jump_m"],
        "force_limit_success": report["force_limit_success"],
        "real_world_physics_audit_report_path": "submissions/dexhand_lab/dataset/real_world_physics_audit.json",
        "real_world_physics_trace_path": "submissions/dexhand_lab/dataset/real_world_physics_trace.csv",
        "physical_interaction_scorecard_path": "submissions/dexhand_lab/outputs/physical_interaction_scorecard.json",
    }
    if update_summary and summary_path.exists():
        summary.update(updates)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return updates


def main() -> int:
    result = build_real_world_physics_audit()
    print("DexHand real-world physics interaction audit")
    print("-------------------------------------------")
    print(f"Physical interaction success: {str(result['physical_interaction_success']).lower()}")
    print(f"Real-world interaction score: {result['real_world_interaction_score']:.3f}")
    print(f"Force closure: {result['average_force_closure_score']:.3f}")
    return 0 if result["physical_interaction_success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

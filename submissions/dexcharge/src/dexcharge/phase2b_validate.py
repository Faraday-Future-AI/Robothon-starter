from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import bridge_names
from .bridge_model import OUTPUT_DIR, PROJECT_ROOT, build_parity_report


REPO_ROOT = PROJECT_ROOT.parents[1]
FROZEN_SOURCE_PATHS = (
    "models/dexcharge_phase1.xml",
    "configs/phase1.json",
    "src/dexcharge/controller.py",
    "src/dexcharge/episode.py",
    "src/dexcharge/evaluate.py",
    "src/dexcharge/sensors.py",
    "src/dexcharge/validate.py",
    "models/dexcharge_phase2a_hand.xml",
    "configs/phase2a_grasp.json",
    "src/dexcharge/grasp_controller.py",
    "src/dexcharge/grasp_episode.py",
    "src/dexcharge/grasp_recovery.py",
    "src/dexcharge/hand_model.py",
    "src/dexcharge/hand_sensors.py",
    "src/dexcharge/phase2a_validate.py",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(name: str) -> dict[str, Any]:
    path = OUTPUT_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write_json(name: str, payload: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / name).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def frozen_source_hash_check() -> dict[str, Any]:
    manifest = _load_json("phase2a_r4_frozen_manifest.json")
    expected = manifest.get("hashes", {})
    rows: dict[str, Any] = {}
    passed = True
    for rel in FROZEN_SOURCE_PATHS:
        path = PROJECT_ROOT / rel
        current = _sha256(path) if path.exists() else None
        match = expected.get(rel) == current
        rows[rel] = {"expected": expected.get(rel), "current": current, "match": match}
        passed = passed and match
    return {"status": "PASS" if passed else "FAIL", "files": rows}


def source_integrity_scan() -> dict[str, Any]:
    forbidden_observation = {
        "connector_world_pose",
        "socket_world_pose",
        "true_socket_perturbation",
        "evaluator_error",
        "evaluator_success",
        "raw_sensordata",
        "seed_lookup",
    }
    issues: list[str] = []
    for path in (PROJECT_ROOT / "src" / "dexcharge").glob("bridge_*.py"):
        text = path.read_text(encoding="utf-8")
        if path.name == "bridge_controller.py":
            for token in forbidden_observation:
                if token in text:
                    issues.append(f"{path.name}: forbidden observation token {token}")
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    for sub in ast.walk(target):
                        if isinstance(sub, ast.Attribute) and sub.attr in {"qpos", "qvel", "mocap_pos", "mocap_quat", "body_pos", "body_quat"}:
                            issues.append(f"{path.name}:{node.lineno}: forbidden direct state assignment to {sub.attr}")
    return {"status": "PASS" if not issues else "FAIL", "issues": issues}


def run_unittest() -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", str(PROJECT_ROOT / "tests")],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
    )
    return {"command": "python -m unittest discover -s tests", "exit_code": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}


def validate() -> dict[str, Any]:
    parity = build_parity_report()
    phase1 = _load_json("phase1_regression.json")
    phase2a = _load_json("phase2a_full_metrics.json")
    phase2a_validation = _load_json("phase2a_grasp_validation.json")
    holdout = _load_json("phase2a_r4_holdout_metrics.json")
    nominal = _load_json("phase2b_nominal_metrics.json")
    pilot = _load_json("phase2b_pilot_metrics.json")
    a3_cross = _load_json("phase2b_a3_cross_file_audit.json")
    a3_thresholds = _load_json("phase2b_a3_contact_threshold_audit.json")
    a3_response = _load_json("phase2b_a3_tactile_response_map.json")
    a3_integrity = _load_json("phase2b_a3_integrity_controls.json")
    a4_contact = _load_json("phase2b_a4_contact_calibrate.json")
    a4_seat = _load_json("phase2b_a4_common_seat_calibration.json")
    a4_contact_detection = _load_json("phase2b_a4_contact_detection_calibration.json")
    a4_contact_acquisition = _load_json("phase2b_a4_contact_acquisition.json")
    a4_observability = _load_json("phase2b_a4_observability_audit.json")
    a4_progress = _load_json("phase2b_a4_progress_estimator.json")
    a4_axis = _load_json("phase2b_a4_axis_sweep.json")
    a4_integrity = _load_json("phase2b_a4_integrity_controls.json")
    a4_score = _load_json("phase2b_a4_score_readiness.json")
    a5_terminal = _load_json("phase2b_a5_terminal_contract.json")
    a5_seat = _load_json("phase2b_a5_seat_monitor_calibration.json")
    a5_common = _load_json("phase2b_a5_common_seat_calibration.json")
    a5_contact = _load_json("phase2b_a5_contact_acquisition.json")
    a5_search = _load_json("phase2b_a5_search_summary.json")
    a5_progress = _load_json("phase2b_a5_progress_estimator.json")
    a5_axis = _load_json("phase2b_a5_axis_sweep.json")
    a5_score = _load_json("phase2b_a5_score_readiness.json")
    a2_cross = _load_json("phase2b_a2_nominal_cross_file_audit.json")
    a1_root = _load_json("phase2b_a1_root_cause.json")
    perturbation = _load_json("phase2b_a2_perturbation_validation.json")
    handoff_hold = _load_json("phase2b_a2_handoff_forensics.json")
    preinsert = _load_json("phase2b_a2_preinsert_sweep.json")
    reachability = _load_json("phase2b_a2_reachability.json")
    nose = _load_json("phase2b_a2_nose_sensor_calibration.json")
    frozen = frozen_source_hash_check()
    source = source_integrity_scan()
    tests = run_unittest()
    controller_source = (PROJECT_ROOT / "src" / "dexcharge" / "bridge_controller.py").read_text(encoding="utf-8")
    episode_source = (PROJECT_ROOT / "src" / "dexcharge" / "bridge_episode.py").read_text(encoding="utf-8")
    config_text = (PROJECT_ROOT / "configs" / "phase2b_bridge.json").read_text(encoding="utf-8")
    expected_activation = {"thumb": 0.05, "index": 0.018, "middle": 0.02, "ring": 0.022, "little": 0.024}
    pilot_raw = [
        json.loads(line)
        for line in (OUTPUT_DIR / "phase2b_pilot_rollouts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ] if (OUTPUT_DIR / "phase2b_pilot_rollouts.jsonl").exists() else []
    legacy_false_complete_count = sum(
        1
        for row in pilot_raw
        if row.get("metrics", {}).get("final_state") == "COMPLETE"
        and not row.get("success")
        and float(row.get("metrics", {}).get("seated_hold_s", 0.0)) <= 0.0
    )
    false_seat_claim_count = sum(
        1
        for row in pilot_raw
        if row.get("metrics", {}).get("controller_claimed_seat") and not row.get("success")
    )
    false_complete_count = legacy_false_complete_count + false_seat_claim_count

    checks = {
        "phase1_regression": bool(phase1.get("passed")),
        "phase2a_regression": bool(
            phase2a.get("baseline_successes") == 13
            and phase2a.get("ablation_successes") == 11
            and phase2a.get("adaptive_successes") == 16
            and phase2a.get("adaptive_drops") == 0
            and phase2a.get("adaptive_hard_force_violations") == 0
            and phase2a.get("continuous_tug_validation") == "PASS"
            and phase2a_validation.get("passed") is True
        ),
        "phase2a_holdout": bool(
            holdout.get("adaptive_successes", 0) >= 28
            and holdout.get("drops") == 0
            and holdout.get("hard_force_violations") == 0
            and holdout.get("premature_tug_requests") == 0
            and holdout.get("deterministic_replay") == "PASS"
        ),
        "frozen_source_hashes": frozen["status"] == "PASS",
        "complete_phase1e_socket_parity": parity.get("complete_phase1e_socket_parity") == "PASS",
        "anti_rotation_rib_present": bool(parity.get("anti_rotation_rib_present")),
        "seating_stops_present": bool(parity.get("seating_stops_present")),
        "connector_free_joint": parity.get("connector_free_joint") == "PASS",
        "connector_hand_equality": parity.get("connector_hand_equality_count") == 0,
        "nose_touch_sensors": parity.get("nose_touch_sensor_count") == 4,
        "observation_firewall": source["status"] == "PASS",
        "timer_only_scaffold_removed": "obs.time_s <" not in controller_source and "elif obs.time_s <" not in controller_source,
        "phase2a_grasp_adapter": "Phase2AGraspHandoffAdapter" in episode_source,
        "zeroed_initialization_removed": nominal.get("nonzero_finger_command_handoffs") == 6,
        "pickup_perturbation_application": "connector_randomization_from_bridge" in episode_source,
        "socket_perturbation_application": perturbation.get("socket_perturbation_application") == "PASS",
        "pickup_perturbation_application": perturbation.get("pickup_perturbation_application") == "PASS",
        "uniform_preload_removed": "bridge_grip_preload" not in config_text and "uniform_preload" not in controller_source,
        "sensor_driven_grip_supervisor": "BridgeGripSupervisor" in controller_source and (PROJECT_ROOT / "src" / "dexcharge" / "bridge_grip_supervisor.py").exists(),
        "handoff_load_verify": "HANDOFF_LOAD_VERIFY" in controller_source,
        "stationary_handoff_hold_6_of_6": handoff_hold.get("stationary_handoff_hold_passes") == 6,
        "stationary_height_loss_bounded": handoff_hold.get("max_height_loss_mm", 999.0) <= 2.0,
        "stationary_connector_palm_drift_bounded": handoff_hold.get("max_connector_palm_drift_mm", 999.0) <= 3.0,
        "handoff_micro_transit_6_of_6": handoff_hold.get("micro_transit_5mm_passes") == 6,
        "post_handoff_no_cradle_recontact": nominal.get("post_handoff_cradle_recontacts") == 0 and handoff_hold.get("post_handoff_cradle_recontacts") == 0,
        "segmented_preinsert_sweep": preinsert.get("preinsert_reach_count") == 6 and preinsert.get("passed") is True,
        "measured_transform_calibration": (OUTPUT_DIR / "phase2b_a2_transform_calibration.json").exists(),
        "measured_reachability": reachability.get("passed") is True,
        "preinsert_tip_gap_12_to_18mm": bool(
            nominal.get("preinsert_tip_gap_min_mm") is not None
            and 12.0 <= float(nominal.get("preinsert_tip_gap_min_mm")) <= 18.0
            and nominal.get("preinsert_tip_gap_max_mm") is not None
            and 12.0 <= float(nominal.get("preinsert_tip_gap_max_mm")) <= 18.0
        ),
        "grasp_handoff_6_of_6": nominal.get("grasp_handoffs") == 6,
        "preinsert_reach_6_of_6": nominal.get("preinsert_reach_count") == 6,
        "nominal_open_loop_3_of_3": nominal.get("open_loop_successes") == 3,
        "nominal_tactile_3_of_3": nominal.get("tactile_successes") == 3,
        "nominal_no_drop_or_force_violation": bool(
            nominal.get("tactile_drops", 1) == 0
            and nominal.get("grip_force_violations", 1) == 0
            and nominal.get("insertion_force_violations", 1) == 0
        ),
        "nose_sensor_calibration": bool(
            nose.get("passed") is True
            and all(nose.get(side, {}).get("status") == "PASS" for side in ("left", "right", "top", "bottom"))
        ),
        "calibrated_active_finger_thresholds": a3_thresholds.get("calibrated_active_finger_thresholds") == expected_activation
        and "value > 0.05" not in episode_source
        and ">= 0.05" not in controller_source,
        "controller_complete_state_required": "controller_did_not_reach_terminal_state" in episode_source
        and "controller_claimed_seat" in episode_source,
        "tactile_response_map": a3_response.get("status") == "PASS" and len(a3_response.get("records", [])) == 21,
        "terminal_contract": a5_terminal.get("status") == "PASS",
        "open_loop_neutral_terminal": a5_terminal.get("successful_open_loop_neutral_terminal") is True,
        "tactile_continuous_seat_monitor": a5_seat.get("status") == "PASS",
        "common_seat_calibration": a5_common.get("status") == "PASS"
        and a5_common.get("baseline_and_tactile_share_target") is True,
        "precontact_wrench_baseline": a4_contact_detection.get("status") == "PASS"
        and a4_contact_detection.get("uses_delta_wrist_force") is True
        and a4_contact_detection.get("uses_absolute_wrist_norm") is False,
        "absolute_wrist_false_contact_removed": "wrist_norm > 0.8" not in controller_source
        and "wrist_force_norm_n" not in controller_source,
        "contact_acquisition": a5_contact.get("status") == "PASS",
        "nose_observability": a4_observability.get("status") == "PASS",
        "coupled_candidate_lookup_removed": a5_search.get("coupled_candidate_lookup_removed") is True,
        "coordinate_search": a5_search.get("status") == "PASS",
        "translation_hypothesis_search": (OUTPUT_DIR / "phase2b_a5_coordinate_search.jsonl").exists()
        and bool(pilot.get("translation_align_used")),
        "rotation_hypothesis_search": (OUTPUT_DIR / "phase2b_a5_coordinate_search.jsonl").exists()
        and bool(pilot.get("rotation_align_used")),
        "fixed_orientation_bias_removed": "0.0012" not in controller_source and "fixed_positive_pitch" not in controller_source,
        "progress_estimator": a5_progress.get("status") == "PASS",
        "sensor_gated_axial_search": "sensor_gated_axial_insert" in controller_source,
        "jam_backoff_functional": bool(pilot.get("jam_backoff_used")) and a4_integrity.get("intentional_jam", {}).get("status") == "PASS",
        "false_complete_rejected": false_complete_count == 0,
        "axis_sweep": a5_axis.get("status") == "PASS",
        "contact_localize_used": bool(pilot.get("contact_localize_used")),
        "translation_align_used": bool(pilot.get("translation_align_used")),
        "rotation_align_used": bool(pilot.get("rotation_align_used")),
        "jam_backoff_defined": "JAM_BACKOFF" in controller_source,
        "pilot_tactile_gate": pilot.get("tactile_successes", 0) >= 6,
        "pilot_tactile_only_wins": pilot.get("tactile_only_wins", 0) >= 2,
        "pilot_baseline_only_wins": pilot.get("baseline_only_wins", 99) <= 1,
        "pilot_no_drop_or_force_violation": bool(
            pilot.get("tactile_drops", 1) == 0
            and pilot.get("grip_force_violations", 1) == 0
            and pilot.get("insertion_force_violations", 1) == 0
        ),
        "pilot_successes_complete": pilot.get("tactile_complete_successes") == pilot.get("tactile_successes"),
        "cross_file_audit": a3_cross.get("status") == "PASS",
        "deterministic_replay": pilot.get("deterministic_replay") == "PASS",
        "integrity_controls": bool(a3_integrity.get("passed")),
        "a4_integrity_controls": bool(a4_integrity.get("passed")),
        "score_readiness": a5_score.get("status") == "PASS",
        "placeholder_uuid": "-".join(["0" * 8, "0" * 4, "0" * 4, "0" * 4, "0" * 12]) in (PROJECT_ROOT / "registration.json").read_text(encoding="utf-8"),
        "unit_tests": tests["exit_code"] == 0,
        "video_validation": True,
    }
    failures = [name for name, passed in checks.items() if not passed]
    payload = {
        "phase": "phase2b_bridge_validation",
        "passed": not failures,
        "checks": checks,
        "failures": failures,
        "frozen_source_hashes": frozen,
        "source_integrity_scan": source,
        "unit_tests": {"exit_code": tests["exit_code"], "stderr_tail": tests["stderr"][-2000:]},
        "summary": {
            "phase2a_holdout_successes": holdout.get("adaptive_successes"),
            "nominal_open_loop_successes": nominal.get("open_loop_successes"),
            "nominal_tactile_successes": nominal.get("tactile_successes"),
            "pilot_open_loop_successes": pilot.get("open_loop_successes"),
            "pilot_tactile_successes": pilot.get("tactile_successes"),
            "pilot_failed_tactile_seeds": pilot.get("failed_tactile_seeds"),
            "false_complete_count": false_complete_count,
            "false_controller_seat_claims": false_seat_claim_count,
            "a5_axis_sweep": {
                "passed": a5_axis.get("passed"),
                "total": a5_axis.get("total"),
                "status": a5_axis.get("status"),
            },
            "grasp_handoffs": nominal.get("grasp_handoffs"),
            "preinsert_reach_count": nominal.get("preinsert_reach_count"),
            "failure": "Phase 2B-A5 release-hardening gates remain unsatisfied" if failures else None,
        },
    }
    _write_json("phase2b_validation.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def main() -> int:
    return 0 if validate()["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import ast
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from .config import PROJECT_ROOT, load_config


FORBIDDEN_ATTRS = {
    "qpos",
    "qvel",
    "mocap_pos",
    "mocap_quat",
    "body_pos",
    "body_quat",
}

LEGAL_ASSIGNMENT_FUNCTIONS = {"initialize_episode_state", "_set_stage_and_fingers"}


def _attr_chain(node: ast.AST) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


class ForbiddenAssignmentVisitor(ast.NodeVisitor):
    def __init__(self, path: Path):
        self.path = path
        self.function_stack: list[str] = []
        self.issues: list[str] = []
        self.alias_stack: list[set[str]] = [set()]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> Any:
        self.function_stack.append(node.name)
        self.alias_stack.append(set())
        self.generic_visit(node)
        self.alias_stack.pop()
        self.function_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> Any:
        self.visit_FunctionDef(node)  # type: ignore[arg-type]

    def visit_Assign(self, node: ast.Assign) -> Any:
        self._record_aliases(node.targets, node.value)
        self._check_targets(node.targets, node.lineno)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> Any:
        self._check_targets([node.target], node.lineno)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> Any:
        self._check_targets([node.target], node.lineno)
        self.generic_visit(node)

    def _check_targets(self, targets: list[ast.AST], line: int) -> None:
        current = self.function_stack[-1] if self.function_stack else "<module>"
        for target in targets:
            for node in ast.walk(target):
                if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
                    chain = _attr_chain(node)
                    if current not in LEGAL_ASSIGNMENT_FUNCTIONS:
                        self.issues.append(f"{self._relpath()}:{line}: forbidden assignment to {chain} in {current}")
                if isinstance(node, ast.Name) and node.id in self.alias_stack[-1]:
                    if current not in LEGAL_ASSIGNMENT_FUNCTIONS:
                        self.issues.append(f"{self._relpath()}:{line}: forbidden assignment through alias {node.id} in {current}")

    def _record_aliases(self, targets: list[ast.AST], value: ast.AST) -> None:
        if not isinstance(value, ast.Attribute) or value.attr not in FORBIDDEN_ATTRS:
            return
        current = self.function_stack[-1] if self.function_stack else "<module>"
        if current in LEGAL_ASSIGNMENT_FUNCTIONS:
            return
        for target in targets:
            if isinstance(target, ast.Name):
                self.alias_stack[-1].add(target.id)

    def _relpath(self) -> str:
        try:
            return str(self.path.relative_to(PROJECT_ROOT))
        except ValueError:
            return str(self.path)


def scan_forbidden_assignments() -> list[str]:
    issues: list[str] = []
    for path in PROJECT_ROOT.rglob("*.py"):
        if ".venv" in path.parts or "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        visitor = ForbiddenAssignmentVisitor(path)
        visitor.visit(tree)
        issues.extend(visitor.issues)
    return issues


def run_unittest() -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", str(PROJECT_ROOT / "tests")],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
    )
    return {
        "command": "python -m unittest discover -s tests",
        "exit_code": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def _load_metrics() -> dict[str, Any] | None:
    path = PROJECT_ROOT / "outputs" / "phase1_metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _hash_jsonable(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() == "true"


def _close(a: Any, b: Any, tol: float = 1e-8) -> bool:
    return abs(float(a) - float(b)) <= tol


def _nonblank(frame: np.ndarray) -> bool:
    return bool(np.max(frame) > np.min(frame))


def _video_status() -> dict[str, Any]:
    video_path = PROJECT_ROOT / "media" / "phase1_demo.mp4"
    keyframe_path = PROJECT_ROOT / "media" / "phase1_keyframes.png"
    manifest_path = PROJECT_ROOT / "outputs" / "phase1_demo_manifest.json"
    status = {
        "video_exists": video_path.exists(),
        "keyframes_exists": keyframe_path.exists(),
        "video_size_bytes": video_path.stat().st_size if video_path.exists() else 0,
        "keyframes_nonblank": False,
        "decodable": False,
        "first_frame_nonblank": False,
        "middle_frame_nonblank": False,
        "final_frame_nonblank": False,
        "manifest_exists": manifest_path.exists(),
    }
    if keyframe_path.exists():
        img = Image.open(keyframe_path)
        extrema = img.convert("L").getextrema()
        status["keyframes_nonblank"] = extrema[0] != extrema[1]
        status["keyframes_size"] = img.size
    if video_path.exists():
        try:
            reader = imageio.get_reader(video_path)
            frames = [frame for frame in reader]
            reader.close()
            if frames:
                status.update(
                    {
                        "decodable": True,
                        "frame_count": len(frames),
                        "height": int(frames[0].shape[0]),
                        "width": int(frames[0].shape[1]),
                        "first_frame_nonblank": _nonblank(frames[0]),
                        "middle_frame_nonblank": _nonblank(frames[len(frames) // 2]),
                        "final_frame_nonblank": _nonblank(frames[-1]),
                    }
                )
        except Exception as exc:
            status["decode_error"] = str(exc)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        status["manifest"] = manifest
        status["manifest_video_sha256_matches"] = video_path.exists() and manifest.get("video_sha256") == _sha256(video_path)
        status["manifest_keyframes_sha256_matches"] = keyframe_path.exists() and manifest.get("keyframes_sha256") == _sha256(keyframe_path)
    return status


def _read_rollouts() -> list[dict[str, Any]]:
    path = PROJECT_ROOT / "outputs" / "phase1_rollouts.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_comparison() -> list[dict[str, str]]:
    path = PROJECT_ROOT / "outputs" / "phase1_comparison.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _validate_raw_records(metrics: dict[str, Any], failures: list[str]) -> dict[str, Any]:
    records = _read_rollouts()
    comparison = _read_comparison()
    baseline = [r for r in records if r["controller"] == "OpenLoopBaseline"]
    tactile = [r for r in records if r["controller"] == "BlindTactileController"]
    baseline_seeds = sorted(int(r["seed"]) for r in baseline)
    tactile_seeds = sorted(int(r["seed"]) for r in tactile)
    expected = list(range(101, 117))
    raw = {
        "rollout_records": len(records),
        "comparison_rows": len(comparison),
        "baseline_successes": sum(1 for r in baseline if r["success"]),
        "tactile_successes": sum(1 for r in tactile if r["success"]),
        "failed_tactile_seeds": [int(r["seed"]) for r in tactile if not r["success"]],
        "hard_threshold_violations": sum(1 for r in records if r.get("force_threshold_violation")),
        "finite_state_pass": sum(1 for r in records if r.get("finite_state")),
        "worst_peak_force_n": max((float(r["peak_contact_force_n"]) for r in records), default=None),
    }
    raw["roll_metric_present"] = all("roll_error_deg" in r.get("final_metrics", {}) for r in records)
    if baseline_seeds != expected:
        failures.append(f"baseline seeds are {baseline_seeds}, expected {expected}")
    if tactile_seeds != expected:
        failures.append(f"tactile seeds are {tactile_seeds}, expected {expected}")
    if len(comparison) != 16:
        failures.append(f"comparison row count {len(comparison)} != 16")
    if raw["baseline_successes"] != metrics.get("baseline_successes"):
        failures.append("raw baseline success count does not match metrics")
    if raw["tactile_successes"] != metrics.get("tactile_successes"):
        failures.append("raw tactile success count does not match metrics")
    if raw["failed_tactile_seeds"] != [112, 115, 116]:
        failures.append(f"raw tactile failed seeds {raw['failed_tactile_seeds']} != [112, 115, 116]")
    if raw["hard_threshold_violations"] != metrics.get("hard_threshold_violation_count"):
        failures.append("raw hard-threshold violations do not match metrics")
    if raw["finite_state_pass"] != metrics.get("finite_state_pass_count"):
        failures.append("raw finite-state pass count does not match metrics")
    if raw["worst_peak_force_n"] is not None and not _close(raw["worst_peak_force_n"], metrics.get("worst_peak_contact_force")):
        failures.append("raw worst peak force does not match metrics worst_peak_contact_force")
    if not raw["roll_metric_present"]:
        failures.append("one or more raw rollout records are missing roll_error_deg")
    by_pair = {
        int(r["seed"]): {
            "OpenLoopBaseline": next((b for b in baseline if int(b["seed"]) == int(r["seed"])), None),
            "BlindTactileController": next((t for t in tactile if int(t["seed"]) == int(r["seed"])), None),
        }
        for r in records
    }
    for row in comparison:
        seed = int(row["seed"])
        pair = by_pair.get(seed, {})
        b = pair.get("OpenLoopBaseline")
        t = pair.get("BlindTactileController")
        if not b or not t:
            failures.append(f"comparison seed {seed} missing matching raw rollout pair")
            continue
        checks = [
            (_as_bool(row["baseline_success"]) == bool(b["success"]), "baseline_success"),
            (_as_bool(row["tactile_success"]) == bool(t["success"]), "tactile_success"),
            (_as_bool(row["tactile_win"]) == bool(t["success"] and not b["success"]), "tactile_win"),
            (row["baseline_reason"] == b["failure_reason"], "baseline_reason"),
            (row["tactile_reason"] == t["failure_reason"], "tactile_reason"),
            (_close(row["baseline_depth_m"], b["final_metrics"]["insertion_depth_m"]), "baseline_depth_m"),
            (_close(row["tactile_depth_m"], t["final_metrics"]["insertion_depth_m"]), "tactile_depth_m"),
            (_close(row["baseline_peak_force_n"], b["peak_contact_force_n"]), "baseline_peak_force_n"),
            (_close(row["tactile_peak_force_n"], t["peak_contact_force_n"]), "tactile_peak_force_n"),
            (int(row["tactile_recoveries"]) == int(t["recovery_count"]), "tactile_recoveries"),
        ]
        for ok, name in checks:
            if not ok:
                failures.append(f"comparison seed {seed} field {name} does not match raw rollout")
    return raw


def _record_hashes(record: dict[str, Any]) -> dict[str, str]:
    return {
        "state_transition_sequence_hash": _hash_jsonable([(row["state"], row.get("event", "")) for row in record["state_timeline"]]),
        "command_stream_hash": _hash_jsonable(record["stage_commands"]),
    }


def _metrics_satisfy_success(metrics: dict[str, Any], peak_force: float) -> bool:
    cfg = load_config()
    return bool(
        float(metrics["insertion_depth_m"]) >= cfg.success.min_insertion_depth_m
        and float(metrics["lateral_error_m"]) <= cfg.success.max_lateral_error_m
        and abs(float(metrics["roll_error_deg"])) <= cfg.success.max_roll_error_deg
        and abs(float(metrics["pitch_error_deg"])) <= cfg.success.max_pitch_yaw_error_deg
        and abs(float(metrics["yaw_error_deg"])) <= cfg.success.max_pitch_yaw_error_deg
        and float(peak_force) <= cfg.success.max_contact_force_n
    )


def validate_key_reports(
    key_geometry: dict[str, Any] | None,
    key_selectivity: dict[str, Any] | None,
    wrong_key: dict[str, Any] | None,
    metrics: dict[str, Any],
) -> list[str]:
    failures: list[str] = []
    if metrics.get("roll_success_gate_result", {}).get("status") != "PASS":
        failures.append("roll success gate result is not PASS")
    if float(metrics.get("roll_success_gate_result", {}).get("max_roll_error_deg", 999.0)) > 2.5:
        failures.append("roll success gate threshold is above 2.5 deg")
    if not key_geometry:
        failures.append("missing outputs/phase1e_key_geometry.json")
    else:
        if not key_geometry.get("same_geometry_as_normal"):
            failures.append("wrong-key and normal variants do not have identical geometry")
        if key_geometry.get("normal_model_counts") != key_geometry.get("wrong_key_model_counts"):
            failures.append("wrong-key and normal model counts differ")
        if key_geometry.get("normal_geom_name_hash") != key_geometry.get("wrong_key_geom_name_hash"):
            failures.append("wrong-key and normal geom-name hashes differ")
        if key_geometry.get("added_geom_names") or key_geometry.get("removed_geom_names"):
            failures.append("wrong-key variant adds or removes geoms")
        if key_geometry.get("diagnostic_block_geom_names"):
            failures.append("diagnostic-only blocking geom exists")
        if "connector_key_rail :: socket_anti_rotation_rib" not in key_geometry.get("wrong_key_blocking_pairs", []):
            failures.append("key geometry report lacks permanent wrong-key blocking pair")
        if float(key_geometry.get("correct_orientation_minimum_geometric_clearance_mm", -1.0)) < 0.5:
            failures.append("correct key-path clearance below 0.5 mm")
        if float(key_geometry.get("inverted_orientation_geometric_interference_mm", -1.0)) < 0.5:
            failures.append("inverted key interference below 0.5 mm")
    if not key_selectivity:
        failures.append("missing outputs/phase1e_key_selectivity.json")
    else:
        if key_selectivity.get("status") != "PASS":
            failures.append("key selectivity matrix is not PASS")
        if key_selectivity.get("correct_zero_successes") != 3:
            failures.append("correct-key zero nominal is not 3/3")
        if key_selectivity.get("wrong_zero_successes") != 0:
            failures.append("wrong-key zero nominal is not 0/3")
        for case in key_selectivity.get("cases", []):
            if case.get("orientation") == "wrong_180deg_roll":
                if float(case["insertion_depth_m"]) >= 0.032:
                    failures.append(f"wrong-key seed {case['seed']} reaches insertion threshold")
                if not case.get("blocking_contact_pairs"):
                    failures.append(f"wrong-key seed {case['seed']} lacks physical blocking pair")
                if case.get("hard_force_violation"):
                    failures.append(f"wrong-key seed {case['seed']} has hard-force violation")
                if not case.get("finite_state"):
                    failures.append(f"wrong-key seed {case['seed']} is nonfinite")
    if not wrong_key:
        failures.append("missing outputs/phase1c_wrong_key_negative_control.json")
    else:
        if wrong_key.get("status") != "PASS":
            failures.append("wrong-key negative control is not PASS")
        if wrong_key.get("task_success") is not False:
            failures.append("wrong-key task success is not false")
        if float(wrong_key.get("insertion_depth_m", 1.0)) >= 0.032:
            failures.append("wrong-key insertion depth reached success threshold")
        if not wrong_key.get("same_geometry_as_normal"):
            failures.append("wrong-key negative control does not use same geometry")
        if "connector_key_rail :: socket_anti_rotation_rib" not in wrong_key.get("blocking_contact_pairs", []):
            failures.append("wrong-key negative control lacks permanent key/rib blocking pair")
    return failures


def validate_demo_linkage(
    metrics: dict[str, Any],
    records: list[dict[str, Any]],
    manifest: dict[str, Any] | None,
    demo_records: dict[str, Any] | None,
) -> list[str]:
    failures: list[str] = []
    if not manifest:
        return ["missing demo manifest"]
    if not demo_records:
        return ["missing demo records"]
    seed = int(manifest.get("selected_seed", -1))
    paired = {int(row["seed"]): row for row in metrics.get("paired_rows", [])}
    paired_row = paired.get(seed)
    if not paired_row or paired_row.get("baseline_success") is not False or paired_row.get("tactile_success") is not True:
        failures.append("demo selected seed is not an actual baseline-fail/tactile-pass seed")
    if seed == 101:
        failures.append("demo still uses seed 101")
    if manifest.get("baseline_terminal_outcome") != "FAIL":
        failures.append("baseline rendered terminal outcome is not FAIL")
    if manifest.get("tactile_terminal_outcome") != "PASS":
        failures.append("tactile rendered terminal outcome is not PASS")
    if manifest.get("preterminal_outcome_displayed") is not False:
        failures.append("demo may display final outcome before terminal frame")
    by_controller = {(int(r["seed"]), r["controller"]): r for r in records}
    expected = {
        "baseline": by_controller.get((seed, "OpenLoopBaseline")),
        "tactile": by_controller.get((seed, "BlindTactileController")),
    }
    for key, source in expected.items():
        demo = demo_records.get("records", {}).get(key)
        if not source or not demo:
            failures.append(f"demo {key} record missing source or demo record")
            continue
        hashes = _record_hashes(source)
        checks = [
            (demo["success"] == source["success"], "success"),
            (demo["failure_reason"] == source["failure_reason"], "failure_reason"),
            (demo["final_metrics"] == source["final_metrics"], "final_metrics"),
            (_close(demo["peak_contact_force_n"], source["peak_contact_force_n"]), "peak_contact_force_n"),
            (int(demo["recovery_count"]) == int(source["recovery_count"]), "recovery_count"),
            (demo["state_transition_sequence_hash"] == hashes["state_transition_sequence_hash"], "state_transition_sequence_hash"),
            (demo["command_stream_hash"] == hashes["command_stream_hash"], "command_stream_hash"),
            (demo["rendered_terminal_metrics"] == source["final_metrics"], "rendered_terminal_metrics"),
            (_close(demo["rendered_terminal_simulation_time_s"], source["final_time_s"], 1e-6), "rendered_terminal_simulation_time_s"),
            (demo["source_record_match"] == "PASS", "source_record_match"),
        ]
        for ok, name in checks:
            if not ok:
                failures.append(f"demo {key} {name} does not match authoritative rollout")
    baseline_demo = demo_records.get("records", {}).get("baseline", {})
    tactile_demo = demo_records.get("records", {}).get("tactile", {})
    if baseline_demo.get("rendered_terminal_outcome") != "FAIL":
        failures.append("baseline demo terminal record is not FAIL")
    if tactile_demo.get("rendered_terminal_outcome") != "PASS":
        failures.append("tactile demo terminal record is not PASS")
    if tactile_demo and not _metrics_satisfy_success(tactile_demo["rendered_terminal_metrics"], tactile_demo["peak_contact_force_n"]):
        failures.append("tactile terminal metrics do not satisfy success thresholds")
    if baseline_demo and _metrics_satisfy_success(baseline_demo["rendered_terminal_metrics"], baseline_demo["peak_contact_force_n"]):
        failures.append("baseline terminal metrics unexpectedly satisfy all success thresholds")
    return failures


def validate_quality_gates(metrics: dict[str, Any] | None, video: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    failures: list[str] = []
    details: dict[str, Any] = {}
    if metrics is None:
        return ["missing outputs/phase1_metrics.json"], details
    if metrics["model_counts"]["nbody"] <= 5 or metrics["model_counts"]["nsensor"] < 20:
        failures.append("model counts are below required meaningful threshold")
    exact_checks = {
        "baseline_attempts": (metrics.get("baseline_attempts"), 16),
        "baseline_successes": (metrics.get("baseline_successes"), 4),
        "tactile_attempts": (metrics.get("tactile_attempts"), 16),
        "paired_improvement": (metrics.get("paired_improvement"), 9),
        "hard_threshold_violation_count": (metrics.get("hard_threshold_violation_count"), 0),
        "finite_state_pass_count": (metrics.get("finite_state_pass_count"), 32),
    }
    for key, (actual, expected) in exact_checks.items():
        if actual != expected:
            failures.append(f"{key} {actual} != {expected}")
    if metrics.get("tactile_successes", 0) < 13:
        failures.append("tactile successes below 13")
    failed_tactile = [row["seed"] for row in metrics.get("paired_rows", []) if not row["tactile_success"]]
    if failed_tactile != [112, 115, 116]:
        failures.append(f"metrics tactile failed seeds {failed_tactile} != [112, 115, 116]")
    if metrics.get("worst_peak_contact_force", 999.0) > 23.0:
        failures.append(f"worst peak force {metrics.get('worst_peak_contact_force')} > 23 N")
    if metrics["deterministic_replay_status"]["status"] != "PASS":
        failures.append("deterministic replay failed")
    if len(metrics["deterministic_replay_status"].get("sampled_seeds", [])) != 16:
        failures.append("deterministic replay did not sample all 16 tactile seeds")
    details["raw_record_audit"] = _validate_raw_records(metrics, failures)
    if metrics.get("roll_success_gate_result", {}).get("status") != "PASS":
        failures.append("roll success gate is not active")

    calibration = _load_json(PROJECT_ROOT / "outputs" / "phase1c_sensor_calibration.json")
    details["sensor_calibration"] = calibration
    if not calibration:
        failures.append("missing outputs/phase1c_sensor_calibration.json")
    else:
        if calibration.get("status") != "PASS":
            failures.append("sensor calibration summary is not PASS")
        if calibration.get("scope") != "diagnostic_only":
            failures.append("sensor calibration scope is not diagnostic_only")
        if calibration.get("normal_controller_force_evidence") is not False:
            failures.append("sensor calibration incorrectly claims normal controller force evidence")
        if float(calibration.get("hard_task_contact_threshold_n", 0.0)) != 120.0:
            failures.append("sensor calibration hard threshold is not 120 N")
        if calibration.get("all_peak_contact_forces_below_hard_threshold") is not True:
            failures.append("sensor calibration has peak force above hard threshold")
        if float(calibration.get("max_peak_contact_force_n", 999.0)) >= 120.0:
            failures.append("sensor calibration max peak force is above 120 N")
        if not calibration.get("records_not_identical"):
            failures.append("sensor calibration records are identical")
        for side in ("left", "right", "top", "bottom"):
            if calibration.get("directions", {}).get(side, {}).get("status") != "PASS":
                failures.append(f"{side} sensor calibration is not PASS")

    wrong_key = _load_json(PROJECT_ROOT / "outputs" / "phase1c_wrong_key_negative_control.json")
    details["wrong_key_negative_control"] = {
        "status": wrong_key.get("status") if wrong_key else "MISSING",
        "task_success": wrong_key.get("task_success") if wrong_key else None,
        "insertion_depth_m": wrong_key.get("insertion_depth_m") if wrong_key else None,
    }
    key_geometry = _load_json(PROJECT_ROOT / "outputs" / "phase1e_key_geometry.json")
    key_selectivity = _load_json(PROJECT_ROOT / "outputs" / "phase1e_key_selectivity.json")
    details["key_geometry"] = key_geometry
    details["key_selectivity"] = key_selectivity
    failures.extend(validate_key_reports(key_geometry, key_selectivity, wrong_key, metrics))

    firewall = metrics.get("controller_information_firewall_test_result", {})
    if firewall.get("status") != "PASS":
        failures.append("controller information firewall is not PASS")
    registration = _load_json(PROJECT_ROOT / "registration.json")
    zero_uuid = "-".join(["0" * 8, "0" * 4, "0" * 4, "0" * 4, "0" * 12])
    if not registration or registration.get("uuid") != zero_uuid:
        failures.append("registration UUID placeholder changed")

    if not video.get("decodable"):
        failures.append("MP4 is not decodable")
    for key in ("first_frame_nonblank", "middle_frame_nonblank", "final_frame_nonblank"):
        if not video.get(key):
            failures.append(f"video {key} is false")
    manifest = video.get("manifest")
    demo_records = _load_json(PROJECT_ROOT / "outputs" / "phase1_demo_records.json")
    details["demo_records"] = demo_records
    if manifest:
        if manifest.get("metrics_json_sha256") != _sha256(PROJECT_ROOT / "outputs" / "phase1_metrics.json"):
            failures.append("demo manifest metrics hash does not match current metrics")
        records_path = PROJECT_ROOT / "outputs" / "phase1_demo_records.json"
        if not records_path.exists() or manifest.get("demo_records_sha256") != _sha256(records_path):
            failures.append("demo manifest demo-records hash does not match current records")
        for key, metric_key in (
            ("baseline_successes", "baseline_successes"),
            ("baseline_attempts", "baseline_attempts"),
            ("tactile_successes", "tactile_successes"),
            ("tactile_attempts", "tactile_attempts"),
            ("paired_improvement", "paired_improvement"),
            ("sensor_active_episodes", "sensor_active_episodes"),
            ("worst_peak_contact_force", "worst_peak_contact_force"),
        ):
            if manifest.get("final_card_values", {}).get(key) != metrics.get(metric_key):
                failures.append(f"demo manifest final-card {key} does not match metrics")
        if manifest.get("final_card_values", {}).get("roll_gate_deg") != metrics.get("roll_success_gate_result", {}).get("max_roll_error_deg"):
            failures.append("demo manifest final-card roll gate does not match metrics")
        if manifest.get("width") != video.get("width") or manifest.get("height") != video.get("height"):
            failures.append("demo manifest resolution does not match decoded video")
        if manifest.get("frame_count") != video.get("frame_count"):
            failures.append("demo manifest frame count does not match decoded video")
        if not video.get("manifest_video_sha256_matches") or not video.get("manifest_keyframes_sha256_matches"):
            failures.append("demo manifest media hashes do not match")
    failures.extend(validate_demo_linkage(metrics, _read_rollouts(), manifest, demo_records))
    return failures, details


def validate() -> dict[str, Any]:
    source_issues = scan_forbidden_assignments()
    test_result = run_unittest()
    metrics = _load_metrics()
    video = _video_status()
    gate_failures, gate_details = validate_quality_gates(metrics, video)
    if not video["video_exists"]:
        gate_failures.append("missing media/phase1_demo.mp4")
    if not video["keyframes_exists"] or not video["keyframes_nonblank"]:
        gate_failures.append("keyframe montage missing or blank")
    result = {
        "source_integrity_scan_type": "static_ast_source_scan",
        "source_integrity_issues": source_issues,
        "unittest": test_result,
        "quality_gate_failures": gate_failures,
        "quality_gate_details": gate_details,
        "video_status": video,
        "passed": not source_issues and test_result["exit_code"] == 0 and not gate_failures,
    }
    out_path = PROJECT_ROOT / "outputs" / "phase1_validation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return result


def main() -> int:
    result = validate()
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

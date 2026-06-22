from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import mujoco

from .config import PROJECT_ROOT, load_config
from .contact_audit import rollout_contact_audit
from .episode import initialize_episode_state, run_episode, write_jsonl
from .keying import key_geometry_report, key_root_cause_report, run_key_selectivity, wrong_key_negative_control
from .scene import Perturbation, WRONG_KEY_SCENE, load_model, new_data, perturbation_from_seed
from .sensors import contact_pair_rows, contact_summary, insertion_metrics, touch_vector


OUTPUT_DIR = PROJECT_ROOT / "outputs"


def _p(seed: int, y: float = 0.0, z: float = 0.0, yaw_deg: float = 0.0, pitch_deg: float = 0.0) -> Perturbation:
    return Perturbation(
        seed=seed,
        socket_y_m=y,
        socket_z_m=z,
        socket_yaw_rad=math.radians(yaw_deg),
        socket_pitch_rad=math.radians(pitch_deg),
    )


def diagnostic_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for repeat in range(3):
        cases.append({"name": f"zero_repeat_{repeat}", "perturbation": _p(9000 + repeat)})
    for mm in (-8, -6, -4, -2, 0, 2, 4, 6, 8):
        cases.append({"name": f"y_{mm:+d}mm", "perturbation": _p(9100 + mm, y=mm / 1000.0)})
        cases.append({"name": f"z_{mm:+d}mm", "perturbation": _p(9200 + mm, z=mm / 1000.0)})
    for deg in (-6, -4, -2, 0, 2, 4, 6):
        cases.append({"name": f"yaw_{deg:+d}deg", "perturbation": _p(9300 + deg, yaw_deg=deg)})
    for deg in (-3, -2, -1, 0, 1, 2, 3):
        cases.append({"name": f"pitch_{deg:+d}deg", "perturbation": _p(9400 + deg, pitch_deg=deg)})
    for y in (-0.008, 0.008):
        for z in (-0.008, 0.008):
            cases.append({"name": f"corner_y{y:+.3f}_z{z:+.3f}", "perturbation": _p(9500 + len(cases), y=y, z=z)})
    extremes = [(-0.008, -0.008, -6, -3), (-0.008, 0.008, 6, -3), (0.008, -0.008, -6, 3), (0.008, 0.008, 6, 3)]
    for y, z, yaw, pitch in extremes:
        cases.append({"name": f"extreme_y{y:+.3f}_z{z:+.3f}_yaw{yaw:+d}_pitch{pitch:+d}", "perturbation": _p(9600 + len(cases), y=y, z=z, yaw_deg=yaw, pitch_deg=pitch)})
    cases.append({"name": "wrong_key_negative_control", "perturbation": _p(9700, yaw_deg=0.0, pitch_deg=0.0), "modifier": {"wrong_key": True}})
    cases.append({"name": "shallow_seating_stop_low_speed", "perturbation": _p(9701)})
    for side in ("left", "right", "top", "bottom"):
        cases.append({"name": f"forced_{side}_rail_contact", "perturbation": _p(9800 + len(cases)), "modifier": {"forced_side": side}})
    return cases


def _validate_case(case: dict[str, Any]) -> dict[str, Any]:
    allowed = {"name", "perturbation", "modifier"}
    extra = sorted(set(case) - allowed)
    if extra:
        raise ValueError(f"diagnostic case {case.get('name', '<unnamed>')} has unsupported fields: {extra}")
    modifier = dict(case.get("modifier") or {})
    allowed_modifiers = {"wrong_key", "forced_side"}
    extra_modifiers = sorted(set(modifier) - allowed_modifiers)
    if extra_modifiers:
        raise ValueError(f"diagnostic case {case['name']} has unsupported modifiers: {extra_modifiers}")
    if modifier.get("wrong_key") and modifier.get("forced_side"):
        raise ValueError(f"diagnostic case {case['name']} combines incompatible modifiers")
    if modifier.get("forced_side") not in (None, "left", "right", "top", "bottom"):
        raise ValueError(f"diagnostic case {case['name']} has invalid forced_side={modifier.get('forced_side')!r}")
    return modifier


def _write_sweep(rows: list[dict[str, Any]]) -> None:
    path = OUTPUT_DIR / "phase1b_sweep.csv"
    fieldnames = [
        "case",
        "controller",
        "success",
        "failure_reason",
        "peak_contact_force_n",
        "insertion_depth_m",
        "lateral_error_m",
        "roll_error_deg",
        "pitch_error_deg",
        "yaw_error_deg",
        "recovery_count",
        "sensor_active",
        "diagnostic_modifier",
        "negative_control_status",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in fieldnames} for row in rows)


CALIBRATION_COMMANDS = {
    "left": (0.050, 0.012, 0.008, 0.0, 0.0, 0.0),
    "right": (0.015, -0.014, 0.008, 0.0, 0.0, 0.0),
    "top": (0.040, 0.0, 0.014, 0.0, 0.0, 0.0),
    "bottom": (0.050, 0.0, -0.008, 0.0, 0.0, 0.0),
}

OPPOSITE_SENSOR = {
    "left": "right",
    "right": "left",
    "top": "bottom",
    "bottom": "top",
}

EXPECTED_CONTACT_SUBSTRING = {
    "left": "socket_left",
    "right": "socket_right",
    "top": "socket_top",
    "bottom": "socket_bottom",
}


def run_directional_touch_calibration(side: str, steps: int = 650) -> dict[str, Any]:
    if side not in CALIBRATION_COMMANDS:
        raise ValueError(f"unknown calibration side {side!r}")
    model = load_model()
    data = new_data(model)
    initialize_episode_state(model, data)
    data.ctrl[:] = CALIBRATION_COMMANDS[side]
    max_touch = {"left": 0.0, "right": 0.0, "top": 0.0, "bottom": 0.0}
    touch_stream: list[dict[str, Any]] = []
    pair_max: dict[str, float] = {}
    peak_force = 0.0
    for step in range(steps):
        mujoco.mj_step(model, data)
        touches = touch_vector(model, data)
        for key, value in touches.items():
            max_touch[key] = max(max_touch[key], float(value))
        for row in contact_pair_rows(model, data):
            force = float(row["force_norm_n"])
            if force > 1e-6:
                pair = str(row["pair"])
                pair_max[pair] = max(pair_max.get(pair, 0.0), force)
        peak_force = max(peak_force, contact_summary(model, data).peak_force_n)
        if step % 25 == 0:
            touch_stream.append(
                {
                    "time_s": round(float(data.time), 5),
                    "touch": {key: round(float(value), 6) for key, value in touches.items()},
                }
            )
    expected = side
    opposite = OPPOSITE_SENSOR[side]
    dominant = max(max_touch, key=max_touch.get)
    expected_value = max_touch[expected]
    opposite_value = max_touch[opposite]
    dominance_ratio = expected_value / max(opposite_value, 1e-9)
    expected_pair_present = any(EXPECTED_CONTACT_SUBSTRING[side] in pair for pair in pair_max)
    failures: list[str] = []
    if expected_value <= 0.001:
        failures.append("expected sensor inactive")
    if dominant != expected:
        failures.append(f"dominant sensor is {dominant}")
    if dominance_ratio < 1.5:
        failures.append(f"dominance ratio {dominance_ratio:.3f} below 1.5")
    if not expected_pair_present:
        failures.append(f"missing physical contact pair containing {EXPECTED_CONTACT_SUBSTRING[side]}")
    return {
        "direction": side,
        "expected_sensor": expected,
        "commanded_stage_ctrl": [round(float(v), 6) for v in CALIBRATION_COMMANDS[side]],
        "max_touch_left_n": round(max_touch["left"], 8),
        "max_touch_right_n": round(max_touch["right"], 8),
        "max_touch_top_n": round(max_touch["top"], 8),
        "max_touch_bottom_n": round(max_touch["bottom"], 8),
        "dominant_sensor": dominant,
        "dominant_value_n": round(max_touch[dominant], 8),
        "opposite_sensor": opposite,
        "opposite_value_n": round(opposite_value, 8),
        "dominance_ratio": round(dominance_ratio, 6),
        "physical_contact_pairs": [
            {"pair": pair, "max_force_n": round(force, 8)}
            for pair, force in sorted(pair_max.items(), key=lambda item: -item[1])
        ],
        "peak_contact_force_n": round(float(peak_force), 8),
        "touch_stream": touch_stream,
        "status": "PASS" if not failures else "FAIL",
        "failure_reason": "; ".join(failures) if failures else "none",
    }


def run_all_sensor_calibrations() -> dict[str, Any]:
    records = {side: run_directional_touch_calibration(side) for side in ("left", "right", "top", "bottom")}
    compact = [
        (
            record["max_touch_left_n"],
            record["max_touch_right_n"],
            record["max_touch_top_n"],
            record["max_touch_bottom_n"],
            record["dominant_sensor"],
        )
        for record in records.values()
    ]
    distinct = len(set(compact)) == 4
    max_peak = max(float(record["peak_contact_force_n"]) for record in records.values())
    below_hard = max_peak < 120.0
    status = "PASS" if distinct and below_hard and all(record["status"] == "PASS" for record in records.values()) else "FAIL"
    return {
        "status": status,
        "scope": "diagnostic_only",
        "normal_controller_force_evidence": False,
        "hard_task_contact_threshold_n": 120.0,
        "all_peak_contact_forces_below_hard_threshold": below_hard,
        "max_peak_contact_force_n": round(max_peak, 8),
        "records_not_identical": distinct,
        "criteria": {
            "expected_sensor_active_n": "> 0.001",
            "dominance_ratio_min": 1.5,
            "expected_sensor_must_be_dominant": True,
            "expected_physical_contact_pair_required": True,
        },
        "directions": records,
    }


def run_wrong_key_negative_control(cfg: Any, perturbation: Perturbation | None = None) -> dict[str, Any]:
    pert = perturbation or _p(9700)
    return wrong_key_negative_control(cfg, pert)


def run_diagnostics() -> dict[str, Any]:
    cfg = load_config()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    sweep_rows: list[dict[str, Any]] = []
    selected_records: list[dict[str, Any]] = []
    for case in diagnostic_cases():
        modifier = _validate_case(case)
        if modifier.get("forced_side"):
            continue
        controllers = ("baseline", "tactile") if case["name"].startswith("zero") else ("tactile",)
        for controller in controllers:
            scene_variant = WRONG_KEY_SCENE if modifier.get("wrong_key") else None
            record = run_episode(
                seed=int(case["perturbation"].seed),
                controller_name=controller,
                config=cfg,
                record_telemetry=False,
                perturbation_override=case["perturbation"],
                scene_variant=scene_variant,
            )
            metrics = record["final_metrics"]
            negative_status = ""
            if modifier.get("wrong_key"):
                has_failed_depth = (not record["success"]) and metrics["insertion_depth_m"] < cfg.success.min_insertion_depth_m
                negative_status = "PASS" if has_failed_depth else "FAIL"
            sweep_rows.append(
                {
                    "case": case["name"],
                    "controller": record["controller"],
                    "success": record["success"],
                    "failure_reason": record["failure_reason"],
                    "peak_contact_force_n": record["peak_contact_force_n"],
                    "insertion_depth_m": metrics["insertion_depth_m"],
                    "lateral_error_m": metrics["lateral_error_m"],
                    "roll_error_deg": metrics["roll_error_deg"],
                    "pitch_error_deg": metrics["pitch_error_deg"],
                    "yaw_error_deg": metrics["yaw_error_deg"],
                    "recovery_count": record["recovery_count"],
                    "sensor_active": record["sensor_active"],
                    "diagnostic_modifier": json.dumps(modifier, sort_keys=True) if modifier else "",
                    "negative_control_status": negative_status,
                }
            )
    sensor_calibration = run_all_sensor_calibrations()
    for side, record in sensor_calibration["directions"].items():
        sweep_rows.append(
            {
                "case": f"forced_{side}_rail_contact",
                "controller": "diagnostic_calibration",
                "success": record["status"] == "PASS",
                "failure_reason": record["failure_reason"],
                "peak_contact_force_n": record["peak_contact_force_n"],
                "insertion_depth_m": "",
                "lateral_error_m": "",
                "roll_error_deg": "",
                "pitch_error_deg": "",
                "yaw_error_deg": "",
                "recovery_count": "",
                "sensor_active": record[f"max_touch_{side}_n"] > 0.001,
                "diagnostic_modifier": json.dumps({"forced_side": side}, sort_keys=True),
                "negative_control_status": "",
            }
        )
    wrong_key_result = run_wrong_key_negative_control(cfg, _p(9700))
    root_cause = key_root_cause_report()
    key_geometry = key_geometry_report(cfg)
    key_selectivity = run_key_selectivity(cfg)
    selected = {
        "zero": _p(9900),
        "seed_101": perturbation_from_seed(101, cfg.perturbation),
        "seed_105": perturbation_from_seed(105, cfg.perturbation),
        "seed_107": perturbation_from_seed(107, cfg.perturbation),
        "worst_force_seed_105": perturbation_from_seed(105, cfg.perturbation),
        "wrong_key_negative_control": _p(9901, yaw_deg=0.0),
    }
    contact_pairs: dict[str, Any] = {}
    command_audit: dict[str, Any] = {}
    for name, perturbation in selected.items():
        scene_variant = WRONG_KEY_SCENE if name == "wrong_key_negative_control" else None
        audit = rollout_contact_audit(
            perturbation=perturbation,
            controller_name="tactile",
            config=cfg,
            max_time_s=min(cfg.simulation.max_time_s, 8.0),
            scene_variant=scene_variant,
        )
        contact_pairs[name] = {"peak_force_n": audit["peak_force_n"], "pair_max_force_n": audit["pair_max_force_n"], "peak_contact_rows": audit["peak_contact_rows"]}
        command_audit[name] = {"max_command_delta": audit["max_command_delta"]}
        selected_records.append({"case": name, "trace": audit["trace"]})
    contact_pairs["wrong_key_negative_control_result"] = wrong_key_result["contact_audit"]
    _write_sweep(sweep_rows)
    (OUTPUT_DIR / "phase1b_contact_pairs.json").write_text(json.dumps(contact_pairs, indent=2, sort_keys=True), encoding="utf-8")
    (OUTPUT_DIR / "phase1b_sensor_calibration.json").write_text(json.dumps(sensor_calibration, indent=2, sort_keys=True), encoding="utf-8")
    (OUTPUT_DIR / "phase1c_sensor_calibration.json").write_text(json.dumps(sensor_calibration, indent=2, sort_keys=True), encoding="utf-8")
    (OUTPUT_DIR / "phase1b_command_audit.json").write_text(json.dumps(command_audit, indent=2, sort_keys=True), encoding="utf-8")
    write_jsonl(OUTPUT_DIR / "phase1b_selected_traces.jsonl", selected_records)
    (OUTPUT_DIR / "phase1c_wrong_key_negative_control.json").write_text(json.dumps(wrong_key_result, indent=2, sort_keys=True), encoding="utf-8")
    (OUTPUT_DIR / "phase1e_key_root_cause.json").write_text(json.dumps(root_cause, indent=2, sort_keys=True), encoding="utf-8")
    (OUTPUT_DIR / "phase1e_key_geometry.json").write_text(json.dumps(key_geometry, indent=2, sort_keys=True), encoding="utf-8")
    (OUTPUT_DIR / "phase1e_key_selectivity.json").write_text(json.dumps(key_selectivity, indent=2, sort_keys=True), encoding="utf-8")
    result = {
        "runtime_s": round(time.perf_counter() - start, 6),
        "cases": len(sweep_rows),
        "wrong_key_negative_control": {
            "status": wrong_key_result["status"],
            "task_success": wrong_key_result["task_success"],
            "insertion_depth_m": wrong_key_result["insertion_depth_m"],
        },
        "sensor_calibration_status": sensor_calibration["status"],
        "key_selectivity_status": key_selectivity["status"],
        "outputs": [
            "outputs/phase1b_sweep.csv",
            "outputs/phase1b_contact_pairs.json",
            "outputs/phase1b_sensor_calibration.json",
            "outputs/phase1c_sensor_calibration.json",
            "outputs/phase1c_wrong_key_negative_control.json",
            "outputs/phase1e_key_root_cause.json",
            "outputs/phase1e_key_geometry.json",
            "outputs/phase1e_key_selectivity.json",
            "outputs/phase1b_command_audit.json",
            "outputs/phase1b_selected_traces.jsonl",
        ],
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def main() -> int:
    run_diagnostics()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

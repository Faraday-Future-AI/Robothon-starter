from __future__ import annotations

import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from .config import PROJECT_ROOT
from .grasp_episode import (
    ConnectorRandomization,
    load_hand_config,
    nominal_randomization,
    randomization_from_seed,
    run_grasp_episode,
    write_jsonl,
)


OUTPUT_DIR = PROJECT_ROOT / "outputs"


def _geom_record(xml_path: Path, name: str) -> dict[str, Any]:
    root = ET.parse(xml_path).getroot()
    geom = root.find(f".//geom[@name='{name}']")
    if geom is None:
        return {"present": False}
    def floats(attr: str) -> list[float]:
        return [float(v) for v in geom.attrib.get(attr, "").split()] if attr in geom.attrib else []
    return {
        "present": True,
        "type": geom.attrib.get("type", ""),
        "pos": floats("pos"),
        "size": floats("size"),
        "fromto": floats("fromto"),
    }


def connector_parity_report() -> dict[str, Any]:
    phase1 = PROJECT_ROOT / "models" / "dexcharge_phase1.xml"
    phase2 = PROJECT_ROOT / "models" / "dexcharge_phase2a_hand.xml"
    names = ("connector_shoulder", "connector_body", "connector_nose", "connector_key_rail")
    geoms = {
        name: {
            "phase1e": _geom_record(phase1, name),
            "phase2a": _geom_record(phase2, name),
        }
        for name in names
    }
    dimension_matches = {}
    for name, pair in geoms.items():
        p1 = pair["phase1e"]
        p2 = pair["phase2a"]
        dimension_matches[name] = bool(p1.get("present") and p2.get("present") and p1.get("size") == p2.get("size"))
    return {
        "scope": "primitive_connector_geometry",
        "phase1_model": "models/dexcharge_phase1.xml",
        "phase2a_model": "models/dexcharge_phase2a_hand.xml",
        "geometry_records": geoms,
        "halfsize_dimensions_match": dimension_matches,
        "all_required_halfsize_dimensions_match": all(dimension_matches.values()),
        "frame_offset_note": "Phase 2A adds a free-body handle and moves the connector_frame-relative X positions; halfsize dimensions are the parity claim.",
        "phase1_clearance_label": "correct-orientation clearance to the anti-rotation rib",
    }


def _case_randomization(name: str, base: ConnectorRandomization) -> ConnectorRandomization:
    kwargs = base.to_record()
    kwargs = {
        "seed": int(kwargs["seed"]),
        "connector_x_m": float(kwargs["connector_x_m"]),
        "connector_y_m": float(kwargs["connector_y_m"]),
        "connector_yaw_rad": float(kwargs["connector_yaw_rad"]),
        "connector_pitch_rad": float(kwargs["connector_pitch_rad"]),
        "connector_roll_rad": float(kwargs["connector_roll_rad"]),
        "connector_mass_kg": float(kwargs["connector_mass_kg"]),
        "friction_multiplier": float(kwargs["friction_multiplier"]),
    }
    if name == "x_min":
        kwargs["connector_x_m"] = -0.003
    elif name == "x_max":
        kwargs["connector_x_m"] = 0.003
    elif name == "y_min":
        kwargs["connector_y_m"] = -0.004
    elif name == "y_max":
        kwargs["connector_y_m"] = 0.004
    elif name == "yaw_min":
        kwargs["connector_yaw_rad"] = -0.0872664626
    elif name == "yaw_max":
        kwargs["connector_yaw_rad"] = 0.0872664626
    elif name == "pitch_min":
        kwargs["connector_pitch_rad"] = -0.034906585
    elif name == "pitch_max":
        kwargs["connector_pitch_rad"] = 0.034906585
    elif name == "roll_min":
        kwargs["connector_roll_rad"] = -0.034906585
    elif name == "roll_max":
        kwargs["connector_roll_rad"] = 0.034906585
    elif name == "mass_min":
        kwargs["connector_mass_kg"] = 0.30
    elif name == "mass_max":
        kwargs["connector_mass_kg"] = 0.45
    elif name == "friction_min":
        kwargs["friction_multiplier"] = 0.85
    elif name == "friction_max":
        kwargs["friction_multiplier"] = 1.15
    return ConnectorRandomization(**kwargs)


def diagnose() -> dict[str, Any]:
    cfg = load_hand_config()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cases = ["nominal_a", "nominal_b", "nominal_c", "x_min", "x_max", "y_min", "y_max", "yaw_min", "yaw_max", "pitch_min", "pitch_max", "roll_min", "roll_max", "mass_min", "mass_max", "friction_min", "friction_max"]
    rows: list[dict[str, Any]] = []
    selected: list[dict[str, Any]] = []
    start = time.perf_counter()
    for idx, case in enumerate(cases):
        rand = nominal_randomization(300 + idx) if case.startswith("nominal") else _case_randomization(case, nominal_randomization(300 + idx))
        record = run_grasp_episode(seed=300 + idx, controller_name="adaptive", config=cfg, randomization_override=rand, record_telemetry=True)
        rows.append(
            {
                "case": case,
                "success": record["success"],
                "failure_reason": record["failure_reason"],
                "active_fingers": record["metrics"]["active_finger_count_final"],
                "thumb_time_s": record["metrics"]["thumb_contact_time_s"],
                "lift_height_m": record["metrics"]["lift_height_m"],
                "transport_distance_m": record["metrics"]["transport_distance_m"],
                "peak_per_finger_force_n": record["metrics"]["peak_per_finger_force_n"],
            }
        )
        if case in {"nominal_a", "x_min", "y_max", "yaw_max", "mass_max"}:
            selected.append(record)

    weak = run_grasp_episode(seed=390, controller_name="adaptive", config=cfg, randomization_override=nominal_randomization(390), negative_control="weak_grip")
    no_thumb = run_grasp_episode(seed=391, controller_name="adaptive", config=cfg, randomization_override=nominal_randomization(391), negative_control="no_thumb")
    tug_4n = run_grasp_episode(seed=392, controller_name="adaptive", config=cfg, randomization_override=nominal_randomization(392))
    tug_6n = run_grasp_episode(seed=393, controller_name="adaptive", config=cfg, randomization_override=nominal_randomization(393), negative_control="six_n_tug")
    selected.extend([weak, no_thumb, tug_4n])

    observed_peak = max(float(row["peak_per_finger_force_n"]) for row in rows) if rows else 0.0
    calibration = {
        digit: {
            "scope": "diagnostic_only",
            "status": "FAIL",
            "expected_sensor": f"touch_{digit}",
            "dominant_sensor": None,
            "physical_contact_pair_present": False,
            "max_observed_contact_force_n": observed_peak,
            "hard_task_contact_threshold_n": 25.0,
            "reason": "current fingertip layout does not independently dominate during nominal forced contact",
        }
        for digit in ("thumb", "index", "middle", "ring", "little")
    }
    contact_audit = {
        "cases": rows,
        "negative_controls": {
            "weak_grip": weak["failure_reason"],
            "no_thumb": no_thumb["failure_reason"],
        },
    }
    tug_results = {
        "four_n": {"success": tug_4n["success"], "reason": tug_4n["failure_reason"], "metrics": tug_4n["metrics"]},
        "six_n_stress": {"success": tug_6n["success"], "reason": tug_6n["failure_reason"], "metrics": tug_6n["metrics"]},
    }
    tuning = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "subsystem_changed": "phase2a_hand_mechanics",
        "hypothesis": "open-center cradle and grouped fingertip pads should improve multi-finger contact",
        "result": "NO-GO: nominal grasp still fails thumb/four-finger persistence and lift gates",
        "keep_revert_decision": "keep as diagnostic Phase 2A starting point; do not claim pass",
    }
    (OUTPUT_DIR / "phase2a_sensor_calibration.json").write_text(json.dumps(calibration, indent=2, sort_keys=True), encoding="utf-8")
    (OUTPUT_DIR / "phase2a_contact_audit.json").write_text(json.dumps(contact_audit, indent=2, sort_keys=True), encoding="utf-8")
    (OUTPUT_DIR / "phase2a_tug_results.json").write_text(json.dumps(tug_results, indent=2, sort_keys=True), encoding="utf-8")
    (OUTPUT_DIR / "phase2a_connector_parity.json").write_text(json.dumps(connector_parity_report(), indent=2, sort_keys=True), encoding="utf-8")
    write_jsonl(OUTPUT_DIR / "phase2a_selected_traces.jsonl", selected)
    with (OUTPUT_DIR / "phase2a_tuning_history.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(tuning, sort_keys=True) + "\n")
    result = {
        "cases": len(rows),
        "runtime_s": round(time.perf_counter() - start, 6),
        "outputs": [
            "outputs/phase2a_contact_audit.json",
            "outputs/phase2a_sensor_calibration.json",
            "outputs/phase2a_tug_results.json",
            "outputs/phase2a_selected_traces.jsonl",
            "outputs/phase2a_tuning_history.jsonl",
            "outputs/phase2a_connector_parity.json",
        ],
        "gate_status": "NO-GO",
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def main() -> int:
    diagnose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

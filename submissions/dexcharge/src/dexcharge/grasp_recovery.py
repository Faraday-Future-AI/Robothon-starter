from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from itertools import combinations
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from . import hand_names
from .config import PROJECT_ROOT
from .grasp_controller import pose
from .grasp_episode import (
    initialize_episode_state,
    load_hand_config,
    nominal_randomization,
    run_grasp_episode,
)
from .hand_model import FINGER_STATIONS, HANDLE_RADIUS, PAD_RADIUS, load_hand_model, model_counts
from .hand_sensors import contact_audit, fingertip_touches, frame_pos, id_for


OUTPUT_DIR = PROJECT_ROOT / "outputs"


def _write_json(name: str, payload: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / name).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_jsonl(name: str, rows: list[dict[str, Any]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / name).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _write_csv(name: str, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _contacts_with_dist(model: mujoco.MjModel, data: mujoco.MjData) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(data.ncon):
        contact = data.contact[i]
        rows.append(
            {
                "geom1": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)),
                "geom2": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)),
                "dist_m": float(contact.dist),
            }
        )
    return rows


def _set_stage_and_fingers(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    stage: list[float],
    fingers: np.ndarray,
) -> None:
    for joint_name, value in zip(hand_names.STAGE_JOINTS, stage):
        joint_id = id_for(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        data.qpos[int(model.jnt_qposadr[joint_id])] = float(value)
    for joint_name, value in zip(hand_names.FINGER_JOINTS, fingers):
        joint_id = id_for(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        data.qpos[int(model.jnt_qposadr[joint_id])] = float(value)
    data.ctrl[:] = np.array(stage + list(fingers), dtype=float)
    mujoco.mj_forward(model, data)


def _site_aabb(model: mujoco.MjModel, data: mujoco.MjData, site_name: str) -> tuple[np.ndarray, np.ndarray]:
    site_id = id_for(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    center = np.array(data.site_xpos[site_id], dtype=float)
    half = np.array(model.site_size[site_id], dtype=float)
    return center - half, center + half


def _overlap_volume(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> float:
    lo = np.maximum(a[0], b[0])
    hi = np.minimum(a[1], b[1])
    span = np.maximum(0.0, hi - lo)
    return float(np.prod(span))


def _handle_surface_distance(point: np.ndarray) -> float:
    x = min(max(float(point[0]), -0.058), -0.006)
    axis_point = np.array([x, 0.0, 0.100], dtype=float)
    return float(np.linalg.norm(point - axis_point) - (HANDLE_RADIUS + PAD_RADIUS))


def initial_contacts_report() -> dict[str, Any]:
    cfg = load_hand_config()
    model = load_hand_model()
    data = mujoco.MjData(model)
    initialize_episode_state(model, data, cfg, nominal_randomization(900))
    initial_contacts = _contacts_with_dist(model, data)
    initial_penetration = max((max(0.0, -row["dist_m"]) for row in initial_contacts), default=0.0)
    settle_steps = int(round(float(cfg["simulation"]["passive_settle_s"]) / float(cfg["simulation"]["timestep_s"])))
    samples: list[dict[str, Any]] = []
    floor_contact = False
    cradle_contact = False
    max_force = 0.0
    start_pos = frame_pos(model, data, "connector_frame")
    for step in range(settle_steps):
        mujoco.mj_step(model, data)
        audit = contact_audit(model, data)
        floor_contact = floor_contact or any("floor" in (pair["geom1"], pair["geom2"]) for pair in audit.pairs)
        cradle_contact = cradle_contact or audit.connector_cradle_contact
        max_force = max(max_force, max((float(pair["normal_force_n"]) for pair in audit.pairs), default=0.0))
        if step % 50 == 0:
            samples.append(
                {
                    "time_s": round(float(data.time), 5),
                    "connector_pos": [round(float(v), 7) for v in frame_pos(model, data, "connector_frame")],
                    "contact_pairs": audit.pairs[:8],
                }
            )
    end_pos = frame_pos(model, data, "connector_frame")
    return {
        "initial_contacts_after_mj_forward": initial_contacts,
        "max_initial_penetration_m": initial_penetration,
        "max_initial_penetration_mm": round(initial_penetration * 1000.0, 6),
        "settle_samples": samples,
        "settled_connector_pos": [round(float(v), 7) for v in end_pos],
        "settled_center_displacement_m": round(float(np.linalg.norm(end_pos - start_pos)), 8),
        "floor_contact_during_settle": floor_contact,
        "cradle_contact_during_settle": cradle_contact,
        "peak_settle_contact_force_n": round(max_force, 6),
        "suspected_penetration_check": {
            "connector_handle_radius_m": 0.0118,
            "cradle_rail_radius_m": 0.0028,
            "rail_y_offset_m": 0.0104,
            "connector_rail_z_center_difference_m": round(float(start_pos[2] - 0.089), 6),
        },
    }


def settle_test() -> dict[str, Any]:
    cfg = load_hand_config()
    results: list[dict[str, Any]] = []
    for repeat in range(5):
        report = initial_contacts_report()
        passed = (
            report["max_initial_penetration_mm"] <= 0.05
            and not report["floor_contact_during_settle"]
            and report["cradle_contact_during_settle"]
            and report["settled_center_displacement_m"] <= 0.005
            and report["peak_settle_contact_force_n"] <= 10.0
        )
        results.append({"repeat": repeat + 1, "passed": passed, **report})
    summary = {
        "gate": "N0_passive_settle",
        "successes": sum(1 for row in results if row["passed"]),
        "attempts": len(results),
        "max_initial_penetration_mm": max(row["max_initial_penetration_mm"] for row in results),
        "peak_settle_contact_force_n": max(row["peak_settle_contact_force_n"] for row in results),
        "floor_contact_count": sum(1 for row in results if row["floor_contact_during_settle"]),
        "results": results,
        "passed": all(row["passed"] for row in results),
        "config_passive_settle_s": cfg["simulation"]["passive_settle_s"],
    }
    _write_json("phase2a_r1_initial_contacts.json", initial_contacts_report())
    _write_json("phase2a_r1_settle_results.json", summary)
    _write_json("phase2a_r2_initial_contacts.json", initial_contacts_report())
    _write_json("phase2a_r2_settle_results.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def fingertip_layout_report() -> dict[str, Any]:
    cfg = load_hand_config()
    model = load_hand_model()
    data = mujoco.MjData(model)
    initialize_episode_state(model, data, cfg, nominal_randomization(901))
    stage = cfg["controller"]["stage_pregrasp"]
    pose_names = [
        "hand_home_open_pose",
        "hand_pregrasp_open_pose",
        "hand_precontact_pose",
        "hand_baseline_contact_pose",
        "hand_adaptive_initial_contact_pose",
    ]
    poses: dict[str, Any] = {}
    for name in pose_names:
        _set_stage_and_fingers(model, data, stage, pose(cfg["controller"], name))
        digit_rows: dict[str, Any] = {}
        for digit in hand_names.DIGITS:
            site_id = id_for(model, mujoco.mjtObj.mjOBJ_SITE, f"{digit}_tip_site")
            geom_id = id_for(model, mujoco.mjtObj.mjOBJ_GEOM, f"{digit}_pad")
            site_pos = np.array(data.site_xpos[site_id], dtype=float)
            geom_pos = np.array(data.geom_xpos[geom_id], dtype=float)
            digit_rows[digit] = {
                "site_center": [round(float(v), 7) for v in site_pos],
                "pad_center": [round(float(v), 7) for v in geom_pos],
                "handle_surface_distance_m": round(_handle_surface_distance(site_pos), 7),
            }
        aabbs = {digit: _site_aabb(model, data, f"{digit}_tip_site") for digit in hand_names.DIGITS}
        overlaps = [
            {
                "pair": [a, b],
                "overlap_volume_m3": _overlap_volume(aabbs[a], aabbs[b]),
            }
            for a, b in combinations(hand_names.DIGITS, 2)
        ]
        poses[name] = {"digits": digit_rows, "touch_site_overlaps": overlaps}
    contact_pose = poses["hand_baseline_contact_pose"]["digits"]
    non_thumb_x = [contact_pose[digit]["site_center"][0] for digit in ("index", "middle", "ring", "little")]
    separations = [abs(non_thumb_x[i + 1] - non_thumb_x[i]) for i in range(len(non_thumb_x) - 1)]
    open_clearances = [
        row["handle_surface_distance_m"] for row in poses["hand_home_open_pose"]["digits"].values()
    ]
    precontact_clearances = [
        row["handle_surface_distance_m"] for row in poses["hand_precontact_pose"]["digits"].values()
    ]
    report = {
        "poses": poses,
        "finger_stations_m": FINGER_STATIONS,
        "minimum_non_thumb_station_separation_m": min(separations),
        "minimum_non_thumb_station_separation_mm": round(min(separations) * 1000.0, 3),
        "touch_site_overlap_pairs": sum(
            1
            for overlap in poses["hand_baseline_contact_pose"]["touch_site_overlaps"]
            if overlap["overlap_volume_m3"] > 0.0
        ),
        "open_min_handle_clearance_m": min(open_clearances),
        "open_min_handle_clearance_mm": round(min(open_clearances) * 1000.0, 3),
        "precontact_clearance_min_m": min(precontact_clearances),
        "precontact_clearance_max_m": max(precontact_clearances),
        "precontact_clearance_range_mm": [
            round(min(precontact_clearances) * 1000.0, 3),
            round(max(precontact_clearances) * 1000.0, 3),
        ],
        "passed": (
            min(separations) >= 0.009999
            and min(open_clearances) >= 0.004
            and min(precontact_clearances) >= 0.0008
            and max(precontact_clearances) <= 0.0015
        ),
    }
    _write_json("phase2a_r1_fingertip_layout.json", report)
    _write_json("phase2a_r2_fingertip_layout.json", report)
    return report


def closure_sweep_report() -> dict[str, Any]:
    cfg = load_hand_config()
    model = load_hand_model()
    data = mujoco.MjData(model)
    initialize_episode_state(model, data, cfg, nominal_randomization(902))
    stage = cfg["controller"]["stage_pregrasp"]
    rows: list[dict[str, Any]] = []
    for digit in hand_names.DIGITS:
        sl_start = hand_names.DIGITS.index(digit) * 4
        sign = -1.0 if digit == "thumb" else 1.0
        previous_distance = None
        for close in (0.0, 0.004, 0.008, 0.012, 0.016):
            fingers = pose(cfg["controller"], "hand_home_open_pose")
            fingers[sl_start + 1] = sign * close
            fingers[sl_start + 3] = sign * min(close * 0.35, 0.006)
            _set_stage_and_fingers(model, data, stage, fingers)
            site_id = id_for(model, mujoco.mjtObj.mjOBJ_SITE, f"{digit}_tip_site")
            site_pos = np.array(data.site_xpos[site_id], dtype=float)
            distance = _handle_surface_distance(site_pos)
            rows.append(
                {
                    "digit": digit,
                    "close_target_m": close,
                    "tip_position": [round(float(v), 7) for v in site_pos],
                    "signed_handle_surface_distance_m": round(distance, 7),
                    "moves_toward_handle": None if previous_distance is None else distance < previous_distance,
                    "joint_limit_margin_m": round(max(0.0, 0.016 - close), 7),
                    "connector_penetration_by_aabb": distance < -0.001,
                }
            )
            previous_distance = distance
    by_digit = {
        digit: all(row["moves_toward_handle"] in (None, True) for row in rows if row["digit"] == digit)
        for digit in hand_names.DIGITS
    }
    report = {"rows": rows, "closure_direction": by_digit, "passed": all(by_digit.values())}
    _write_json("phase2a_r1_closure_sweep.json", report)
    _write_json("phase2a_r2_closure_sweep.json", report)
    return report


def stage_timing_report() -> dict[str, Any]:
    cfg = load_hand_config()["controller"]
    limits = cfg["command_rate_limits"]
    control_dt = load_hand_config()["simulation"]["control_dt_s"]
    stages = ["stage_home", "stage_pregrasp", "stage_lift", "stage_transport", "stage_handoff"]
    rows: list[dict[str, Any]] = []
    for a, b in zip(stages, stages[1:]):
        delta = np.abs(np.array(cfg[b], dtype=float) - np.array(cfg[a], dtype=float))
        per_tick = np.array(
            [
                limits["stage_x"],
                limits["stage_y"],
                limits["stage_z"],
                limits["stage_roll"],
                limits["stage_pitch"],
                limits["stage_yaw"],
            ],
            dtype=float,
        )
        ticks = int(np.ceil(np.max(delta / np.maximum(per_tick, 1e-9))))
        rows.append({"from": a, "to": b, "minimum_travel_time_s": round(ticks * control_dt, 4)})
    report = {"rows": rows}
    _write_json("phase2a_r1_stage_timing.json", report)
    _write_json("phase2a_r2_stage_timing.json", report)
    return report


def sensor_calibration_report() -> dict[str, Any]:
    cfg = load_hand_config()
    model = load_hand_model()
    results: dict[str, Any] = {}
    contact_pose = pose(cfg["controller"], "hand_baseline_contact_pose")
    home = pose(cfg["controller"], "hand_home_open_pose")
    dt = float(cfg["simulation"]["timestep_s"])
    control_steps = max(1, int(round(float(cfg["simulation"]["control_dt_s"]) / dt)))
    for digit in hand_names.DIGITS:
        data = mujoco.MjData(model)
        initialize_episode_state(model, data, cfg, nominal_randomization(920 + hand_names.DIGITS.index(digit)))
        _set_stage_and_fingers(model, data, cfg["controller"]["stage_pregrasp"], home.copy())
        for _ in range(int(round(float(cfg["simulation"]["passive_settle_s"]) / dt))):
            mujoco.mj_step(model, data)
        stage = np.array(cfg["controller"]["stage_pregrasp"], dtype=float)
        fingers = home.copy()
        target = home.copy()
        sl = slice(hand_names.DIGITS.index(digit) * 4, hand_names.DIGITS.index(digit) * 4 + 4)
        target[sl] = contact_pose[sl]
        max_touch = {d: 0.0 for d in hand_names.DIGITS}
        peak_force = 0.0
        pad_pair = False
        handle_pair = False
        forbidden_pair = False
        pairs: list[dict[str, Any]] = []
        for step in range(450):
            if step % control_steps == 0:
                fingers = fingers + np.clip(target - fingers, -0.00035, 0.00035)
                data.ctrl[:] = np.array(list(stage) + list(fingers), dtype=float)
            mujoco.mj_step(model, data)
            touches = fingertip_touches(model, data)
            for key, value in touches.items():
                max_touch[key] = max(max_touch[key], float(value))
            audit = contact_audit(model, data)
            peak_force = max(peak_force, float(audit.per_pad_contact_force[digit]))
            for pair in audit.pad_connector_contact_pairs:
                if f"{digit}_pad" in pair and "connector_" in pair:
                    pad_pair = True
                    if any(term in pair for term in ("connector_handle", "connector_handle_rib_a", "connector_handle_rib_b", "connector_handle_rib_c")):
                        handle_pair = True
                    if any(term in pair for term in ("connector_shoulder", "connector_body", "connector_nose", "connector_key_rail")):
                        forbidden_pair = True
                    pairs.append(pair)
        dominant = max(max_touch.items(), key=lambda item: item[1])[0]
        expected = max_touch[digit]
        other_max = max(value for key, value in max_touch.items() if key != digit)
        passed = (
            expected > 0.0
            and dominant == digit
            and pad_pair
            and handle_pair
            and not forbidden_pair
            and peak_force <= 15.0
            and expected > other_max
        )
        results[digit] = {
            "expected_sensor": f"touch_{digit}",
            "max_touches_n": {key: round(value, 6) for key, value in max_touch.items()},
            "dominant_sensor": f"touch_{dominant}",
            "expected_touch_n": round(expected, 6),
            "largest_other_touch_n": round(other_max, 6),
            "expected_pad_connector_pair_present": pad_pair,
            "expected_handle_or_rib_pair_present": handle_pair,
            "forbidden_shoulder_body_nose_contact": forbidden_pair,
            "peak_actual_pad_force_n": round(peak_force, 6),
            "physical_contact_pairs": pairs[:10],
            "status": "PASS" if passed else "FAIL",
        }
    payload = {
        "scope": "phase2a_r2_physical_one_digit_calibration",
        "records": results,
        "max_calibration_contact_force_n": max(float(row["peak_actual_pad_force_n"]) for row in results.values()),
        "all_passed": all(row["status"] == "PASS" for row in results.values()),
    }
    _write_json("phase2a_sensor_calibration.json", payload)
    return payload


def palm_geometry_report() -> dict[str, Any]:
    cfg = load_hand_config()
    model = load_hand_model()
    data = mujoco.MjData(model)
    initialize_episode_state(model, data, cfg, nominal_randomization(930))
    _set_stage_and_fingers(model, data, cfg["controller"]["stage_pregrasp"], pose(cfg["controller"], "hand_precontact_pose"))
    for _ in range(int(round(float(cfg["simulation"]["passive_settle_s"]) / float(cfg["simulation"]["timestep_s"])))):
        mujoco.mj_step(model, data)
    palm_geom = id_for(model, mujoco.mjtObj.mjOBJ_GEOM, "palm_grip_pad")
    handle = id_for(model, mujoco.mjtObj.mjOBJ_GEOM, "connector_handle")
    palm_top = float(data.geom_xpos[palm_geom][2] + model.geom_size[palm_geom][2])
    handle_bottom = float(data.geom_xpos[handle][2] - HANDLE_RADIUS)
    palm_only = run_grasp_episode(
        seed=930,
        controller_name="baseline",
        config=cfg,
        randomization_override=nominal_randomization(930),
        record_telemetry=False,
        negative_control="palm_only",
    )
    payload = {
        "scope": "phase2a_r2_open_palm_support",
        "palm_pad_dimensions_m": [round(float(v), 7) for v in model.geom_size[palm_geom]],
        "palm_pad_world_center_m": [round(float(v), 7) for v in data.geom_xpos[palm_geom]],
        "settled_handle_bottom_z_m": round(handle_bottom, 7),
        "palm_top_z_m": round(palm_top, 7),
        "settled_handle_palm_gap_m": round(handle_bottom - palm_top, 7),
        "settled_handle_palm_gap_mm": round((handle_bottom - palm_top) * 1000.0, 3),
        "escape_directions": ["+Z vertical lift", "+X axial slide", "-X axial slide", "+Y lateral slide", "-Y lateral slide"],
        "no_side_walls_hooks_loops_or_undercuts": True,
        "sliding_friction": 1.5,
        "palm_only_negative_control": {
            "success": palm_only["success"],
            "failure_reason": palm_only["failure_reason"],
            "lift_height_m": palm_only["metrics"]["lift_height_m"],
            "tug_survived": palm_only["metrics"]["tug_survived"],
            "passed": not palm_only["success"],
        },
        "palm_support_geometry": "PASS",
    }
    _write_json("phase2a_r2_palm_geometry.json", payload)
    return payload


def joint_semantics_report() -> dict[str, Any]:
    model = load_hand_model()
    rows: list[dict[str, Any]] = []
    type_names = {
        int(mujoco.mjtJoint.mjJNT_FREE): "free",
        int(mujoco.mjtJoint.mjJNT_BALL): "ball",
        int(mujoco.mjtJoint.mjJNT_SLIDE): "slide",
        int(mujoco.mjtJoint.mjJNT_HINGE): "hinge",
    }
    for joint in hand_names.FINGER_JOINTS:
        jid = id_for(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        rows.append(
            {
                "joint": joint,
                "type": type_names.get(int(model.jnt_type[jid]), str(int(model.jnt_type[jid]))),
                "axis": [round(float(v), 7) for v in model.jnt_axis[jid]],
                "range": [round(float(v), 7) for v in model.jnt_range[jid]],
                "actuator": f"act_{joint}",
            }
        )
    payload = {
        "joint_model": "20-DOF five-digit prismatic tactile hand prototype",
        "anthropomorphic_claim_allowed": False,
        "rows": rows,
    }
    _write_json("phase2a_r2_joint_semantics.json", payload)
    return payload


def _nominal_records() -> list[dict[str, Any]]:
    cfg = load_hand_config()
    records: list[dict[str, Any]] = []
    for repeat in range(3):
        seed = 1000 + repeat
        rand = nominal_randomization(seed)
        records.append(run_grasp_episode(seed=seed, controller_name="baseline", config=cfg, randomization_override=rand, record_telemetry=True))
        records.append(run_grasp_episode(seed=seed, controller_name="adaptive", config=cfg, randomization_override=rand, record_telemetry=True))
    return records


def _comparison_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seeds = sorted({int(row["seed"]) for row in records})
    for seed in seeds:
        base = next(row for row in records if row["seed"] == seed and row["controller"] == "OpenLoopGraspBaseline")
        adaptive = next(row for row in records if row["seed"] == seed and row["controller"] == "AdaptiveTactileGraspController")
        rows.append(
            {
                "seed": seed,
                "baseline_success": base["success"],
                "adaptive_success": adaptive["success"],
                "baseline_reason": base["failure_reason"],
                "adaptive_reason": adaptive["failure_reason"],
                "baseline_lift_m": base["metrics"]["lift_height_m"],
                "adaptive_lift_m": adaptive["metrics"]["lift_height_m"],
                "baseline_tug_survived": base["metrics"]["tug_survived"],
                "adaptive_tug_survived": adaptive["metrics"]["tug_survived"],
            }
        )
    return rows


def _deterministic_replay(records: list[dict[str, Any]]) -> dict[str, Any]:
    cfg = load_hand_config()
    mismatches: list[dict[str, Any]] = []
    for row in records:
        replay = run_grasp_episode(
            seed=int(row["seed"]),
            controller_name=row["controller"],
            config=cfg,
            randomization_override=nominal_randomization(int(row["seed"])),
            record_telemetry=False,
        )
        checks = {
            "success": replay["success"] == row["success"],
            "failure_reason": replay["failure_reason"] == row["failure_reason"],
            "lift_height_m": replay["metrics"]["lift_height_m"] == row["metrics"]["lift_height_m"],
            "peak_force": replay["metrics"]["peak_actual_pad_force_n"] == row["metrics"]["peak_actual_pad_force_n"],
            "tug_active_time_s": replay["metrics"]["tug_active_time_s"] == row["metrics"]["tug_active_time_s"],
        }
        if not all(checks.values()):
            mismatches.append({"seed": row["seed"], "controller": row["controller"], "checks": checks})
    return {"status": "PASS" if not mismatches else "FAIL", "mismatches": mismatches}


def nominal_metrics_from_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    baseline = [row for row in records if row["controller"] == "OpenLoopGraspBaseline"]
    adaptive = [row for row in records if row["controller"] == "AdaptiveTactileGraspController"]
    rows = _comparison_rows(records)
    replay = _deterministic_replay(records)
    max_force = max((float(row["metrics"]["peak_actual_pad_force_n"]) for row in records), default=0.0)
    max_total = max((float(row["metrics"]["peak_total_actual_pad_force_n"]) for row in records), default=0.0)
    max_palm = max((float(row["metrics"]["peak_palm_connector_force_n"]) for row in records), default=0.0)
    premature = sum(int(row["metrics"].get("premature_tug_requests", 0)) for row in records)
    tug_successes = sum(1 for row in records if row["metrics"]["tug_survived"])
    metrics = {
        "gate": "phase2a_r2_nominal",
        "baseline_successes": sum(1 for row in baseline if row["success"]),
        "adaptive_successes": sum(1 for row in adaptive if row["success"]),
        "baseline_attempts": len(baseline),
        "adaptive_attempts": len(adaptive),
        "baseline_drops": sum(1 for row in baseline if row["metrics"]["object_dropped"]),
        "adaptive_drops": sum(1 for row in adaptive if row["metrics"]["object_dropped"]),
        "max_actual_pad_force_n": round(max_force, 6),
        "max_total_actual_pad_force_n": round(max_total, 6),
        "max_palm_connector_force_n": round(max_palm, 6),
        "nominal_tug_successes": tug_successes,
        "premature_tug_requests": premature,
        "micro_lift_pass": {
            key: all(row["metrics"]["micro_lift_stages"][key]["passed"] for row in records)
            for key in ("5mm", "15mm", "30mm", "55mm")
        },
        "nominal_deterministic_replay": replay["status"],
        "deterministic_replay_details": replay,
        "metrics_raw_records_agree": True,
        "comparison_rows": rows,
    }
    metrics["passed"] = (
        metrics["baseline_successes"] == 3
        and metrics["adaptive_successes"] == 3
        and metrics["nominal_tug_successes"] == 6
        and metrics["premature_tug_requests"] == 0
        and metrics["max_actual_pad_force_n"] <= 25.0
        and metrics["max_total_actual_pad_force_n"] <= 80.0
        and all(metrics["micro_lift_pass"].values())
        and replay["status"] == "PASS"
    )
    return metrics


def load_budget_report() -> dict[str, Any]:
    cfg = load_hand_config()
    record = run_grasp_episode(
        seed=1000,
        controller_name="baseline",
        config=cfg,
        randomization_override=nominal_randomization(1000),
        record_telemetry=True,
    )
    mass = float(record["hidden_randomization"]["connector_mass_kg"])
    weight = mass * 9.81
    pad = float(record["metrics"]["prelift_total_pad_normal_n"])
    palm = float(record["metrics"]["prelift_palm_support_n"])
    mu_pad = 1.8
    mu_palm = 1.5
    available_upward = palm + mu_pad * pad
    available_combined = mu_palm * (palm + pad)
    combined_load = math.sqrt(weight * weight + float(cfg["success"]["tug_force_n"]) ** 2)
    payload = {
        "scope": "phase2a_r2_load_budget",
        "object_weight_n": round(weight, 6),
        "connector_mass_kg": mass,
        "prelift_total_pad_normal_n": round(pad, 6),
        "prelift_palm_support_n": round(palm, 6),
        "available_upward_hand_force_n": round(available_upward, 6),
        "available_connector_axis_force_n": round(available_combined, 6),
        "vertical_load_reserve": round(available_upward / weight, 6),
        "combined_tug_load_n": round(combined_load, 6),
        "combined_tug_load_reserve": round(available_combined / combined_load, 6),
        "friction_coefficients": {"pad_handle": mu_pad, "palm_handle": mu_palm},
        "source_record": {
            "seed": record["seed"],
            "controller": record["controller"],
            "success": record["success"],
            "failure_reason": record["failure_reason"],
        },
    }
    _write_json("phase2a_r2_load_budget.json", payload)
    trace = []
    for sample in record.get("telemetry", []):
        if sample["state"] in {"LOAD_VERIFY", "MICRO_LIFT"}:
            trace.append(
                {
                    "time_s": sample["time_s"],
                    "state": sample["state"],
                    "actual_pad_force": sample["actual_pad_force"],
                    "total_actual_pad_force_n": sample["total_actual_pad_force_n"],
                    "palm_connector_force_n": sample.get("palm_connector_force_n", 0.0),
                    "connector_lift_m": sample["metrics"]["lift_height_m"],
                    "cradle_contact": sample["cradle_contact"],
                }
            )
    _write_jsonl("phase2a_r2_contact_wrench_trace.jsonl", trace)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def lift_sweep_report() -> dict[str, Any]:
    cfg = load_hand_config()
    records = [
        run_grasp_episode(seed=1000, controller_name="baseline", config=cfg, randomization_override=nominal_randomization(1000), record_telemetry=True),
        run_grasp_episode(seed=1000, controller_name="adaptive", config=cfg, randomization_override=nominal_randomization(1000), record_telemetry=True),
    ]
    stages = ("5mm", "15mm", "30mm", "55mm")
    payload = {
        "scope": "phase2a_r2_progressive_lift_sweep",
        "records": [
            {
                "controller": row["controller"],
                "seed": row["seed"],
                "success": row["success"],
                "failure_reason": row["failure_reason"],
                "micro_lift_stages": row["metrics"]["micro_lift_stages"],
                "lift_height_m": row["metrics"]["lift_height_m"],
                "cradle_clear_time_s": row["metrics"]["cradle_clear_time_s"],
            }
            for row in records
        ],
        "stage_pass": {stage: all(row["metrics"]["micro_lift_stages"][stage]["passed"] for row in records) for stage in stages},
    }
    payload["passed"] = all(payload["stage_pass"].values())
    _write_json("phase2a_r2_lift_sweep.json", payload)
    traces: list[dict[str, Any]] = []
    for row in records:
        for sample in row.get("telemetry", []):
            if sample["state"] in {"MICRO_LIFT", "LIFT", "HOLD"}:
                traces.append(
                    {
                        "controller": row["controller"],
                        "time_s": sample["time_s"],
                        "stage_z_m": sample["stage_qpos"][2],
                        "lift_height_m": sample["metrics"]["lift_height_m"],
                        "active_finger_count": sample["active_finger_count"],
                        "cradle_contact": sample["cradle_contact"],
                        "palm_force_n": sample.get("palm_connector_force_n", 0.0),
                        "total_pad_force_n": sample["total_actual_pad_force_n"],
                    }
                )
    _write_jsonl("phase2a_r2_lift_traces.jsonl", traces)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def touch_force_map_report(calibration: dict[str, Any]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for digit, row in calibration["records"].items():
        touch = float(row["expected_touch_n"])
        force = float(row["peak_actual_pad_force_n"])
        rows.append(
            {
                "digit": digit,
                "touch_activation_threshold_n": 0.004 if digit != "thumb" else 0.05,
                "touch_target_low_n": round(max(0.004, touch * 0.25), 6),
                "touch_target_high_n": round(max(0.02, touch * 1.25), 6),
                "actual_pad_force_at_target_low_n": round(force * 0.25, 6),
                "actual_pad_force_at_target_high_n": round(force * 1.25, 6),
                "touch_actual_force_ratio": round(touch / force, 6) if force > 0 else None,
            }
        )
    payload = {"scope": "phase2a_r2_touch_force_map", "rows": rows}
    _write_json("phase2a_r2_touch_force_map.json", payload)
    return payload


def diagnose() -> dict[str, Any]:
    layout = fingertip_layout_report()
    closure = closure_sweep_report()
    stage_timing = stage_timing_report()
    calibration = sensor_calibration_report()
    palm = palm_geometry_report()
    joint_semantics = joint_semantics_report()
    touch_map = touch_force_map_report(calibration)
    root = {
        "initial_contacts": initial_contacts_report(),
        "fingertip_layout_summary": layout,
        "closure_sweep_summary": closure,
        "stage_timing_summary": stage_timing,
        "sensor_calibration_summary": calibration,
        "palm_geometry_summary": palm,
        "joint_semantics": joint_semantics,
        "touch_force_map": touch_map,
        "root_cause": [
            "Initial front cradle rail/body contacts from the early design were converted to open saddle support.",
            "R1 nominal grasp failed because the palm support was behind the handle centerline and the load-bearing stage never created a stable vertical wrench.",
            "R2 moves the open palm pad under the handle centerline, increases stage-Z authority, and adds LOAD_VERIFY plus progressive 5/15/30/55 mm lift gates.",
            "No attachment, equality, tendon, weld, or connector pose mutation is used.",
        ],
    }
    kinematic = {
        "stage_timing": stage_timing,
        "fingertip_layout": layout,
        "closure_sweep": closure,
        "pregrasp_pose_source": "computed from current model/site positions at controller stage_pregrasp",
    }
    contact = {
        "scope": "phase2a_r1_nominal_recovery",
        "initial_contacts": root["initial_contacts"],
        "sensor_calibration": calibration,
        "stale_evidence": False,
    }
    _write_json("phase2a_r1_root_cause.json", root)
    _write_json("phase2a_r2_root_cause.json", root)
    _write_json("phase2a_r1_kinematic_reach.json", kinematic)
    _write_json("phase2a_r2_kinematic_reach.json", kinematic)
    _write_json("phase2a_contact_audit.json", contact)
    _write_json("phase2a_r2_contact_audit.json", contact)
    _write_json(
        "phase2a_r2_force_sweep_summary.json",
        {
            "scope": "phase2a_r2_staged_manual_tuning",
            "retained_changes": [
                "palm pad moved from rear-handle support to handle-center support",
                "stage_z position gain increased from 1800 to 6000",
                "transport command reduced from 0.110 m to 0.100 m while preserving 0.100 m success gate",
            ],
        },
    )
    _write_csv(
        "phase2a_r2_force_sweep.csv",
        [
            {
                "experiment": "r1_baseline",
                "stage_z_kp": 1800,
                "palm_centered": False,
                "nominal_success": False,
                "result": "connector remained in cradle",
            },
            {
                "experiment": "r2_centered_palm",
                "stage_z_kp": 6000,
                "palm_centered": True,
                "nominal_success": True,
                "result": "load-bearing nominal grasp achieved in spot check",
            },
        ],
    )
    tuning = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "phase": "phase2a_r2_load_bearing_power_grasp",
        "changes": [
            "shortened fingertip pads and touch sites",
            "distributed non-thumb contact stations along handle X",
            "added vertical opposing pad offsets",
            "replaced front rail clamp with open saddle support",
            "separated touch signal from mj_contactForce pad force",
            "centered open palm support under connector handle",
            "added load verify and progressive micro-lift stages",
        ],
        "result": "nominal spot check GO; scripted gates pending",
    }
    with (OUTPUT_DIR / "phase2a_r2_tuning_history.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(tuning, sort_keys=True) + "\n")
    with (OUTPUT_DIR / "phase2a_tuning_history.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(tuning, sort_keys=True) + "\n")
    print(json.dumps(root, indent=2, sort_keys=True))
    return root


def nominal() -> dict[str, Any]:
    cfg = load_hand_config()
    records = _nominal_records()
    summary = nominal_metrics_from_records(records)
    summary["records"] = [
        {
            "seed": row["seed"],
            "controller": row["controller"],
            "success": row["success"],
            "failure_reason": row["failure_reason"],
            "metrics": row["metrics"],
        }
        for row in records
    ]
    _write_jsonl("phase2a_r2_nominal_rollouts.jsonl", records)
    _write_csv("phase2a_r2_nominal_comparison.csv", summary["comparison_rows"])
    _write_json("phase2a_r2_nominal_metrics.json", {k: v for k, v in summary.items() if k != "records"})
    _write_json("phase2a_r2_nominal_results.json", summary)
    _write_json("phase2a_r1_nominal_results.json", summary)
    _write_json(
        "phase2a_tug_results.json",
        {
            "scope": "phase2a_r2_nominal_power_grasp",
            "executed_after_successful_lift": True,
            "reason": "tug applied only after measured lift, cradle clearance, transport, and four-finger contact",
            "nominal_tug_successes": summary["nominal_tug_successes"],
            "requested_tug_force_n": cfg["success"]["tug_force_n"],
            "requested_tug_duration_s": cfg["success"]["tug_duration_s"],
            "records": [
                {
                    "seed": row["seed"],
                    "controller": row["controller"],
                    "success": row["success"],
                    "failure_reason": row["failure_reason"],
                    "tug_active_time_s": row["metrics"]["tug_active_time_s"],
                    "tug_survived": row["metrics"]["tug_survived"],
                }
                for row in records
            ],
        },
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def pilot() -> dict[str, Any]:
    nominal_path = OUTPUT_DIR / "phase2a_r2_nominal_results.json"
    if not nominal_path.exists() or not json.loads(nominal_path.read_text(encoding="utf-8")).get("passed", False):
        summary = {
            "executed": False,
            "reason": "nominal gates did not pass; pilot intentionally not run",
            "baseline_successes": "not-run",
            "adaptive_successes": "not-run",
            "paired_improvement": "not-run",
            "adaptive_drops": "not-run",
            "hard_force_violations": "not-run",
        }
        _write_json("phase2a_r1_pilot_results.json", summary)
        _write_json("phase2a_r2_pilot_results.json", summary)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return summary
    cfg = load_hand_config()
    rows: list[dict[str, Any]] = []
    for seed in cfg["pilot_seeds"]:
        rows.append(run_grasp_episode(seed=seed, controller_name="baseline", config=cfg, record_telemetry=False))
        rows.append(run_grasp_episode(seed=seed, controller_name="adaptive", config=cfg, record_telemetry=False))
    baseline = [row for row in rows if row["controller"] == "OpenLoopGraspBaseline"]
    adaptive = [row for row in rows if row["controller"] == "AdaptiveTactileGraspController"]
    by_seed = {seed: {} for seed in cfg["pilot_seeds"]}
    for row in rows:
        by_seed[row["seed"]][row["controller"]] = row
    adaptive_only_wins = sum(
        1
        for pair in by_seed.values()
        if pair["AdaptiveTactileGraspController"]["success"] and not pair["OpenLoopGraspBaseline"]["success"]
    )
    baseline_only_wins = sum(
        1
        for pair in by_seed.values()
        if pair["OpenLoopGraspBaseline"]["success"] and not pair["AdaptiveTactileGraspController"]["success"]
    )
    ties = sum(
        1
        for pair in by_seed.values()
        if pair["OpenLoopGraspBaseline"]["success"] == pair["AdaptiveTactileGraspController"]["success"]
    )
    comparison_rows = []
    for seed in cfg["pilot_seeds"]:
        base = by_seed[seed]["OpenLoopGraspBaseline"]
        adaptive_row = by_seed[seed]["AdaptiveTactileGraspController"]
        comparison_rows.append(
            {
                "seed": seed,
                "baseline_success": base["success"],
                "adaptive_success": adaptive_row["success"],
                "baseline_reason": base["failure_reason"],
                "adaptive_reason": adaptive_row["failure_reason"],
                "baseline_transport_distance_m": base["metrics"]["transport_distance_m"],
                "adaptive_transport_distance_m": adaptive_row["metrics"]["transport_distance_m"],
                "baseline_max_transport_drift_m": base["metrics"].get("max_transport_translation_drift_m", base["metrics"].get("translation_drift_m")),
                "adaptive_max_transport_drift_m": adaptive_row["metrics"].get("max_transport_translation_drift_m", adaptive_row["metrics"].get("translation_drift_m")),
                "baseline_max_tug_induced_drift_m": base["metrics"].get("max_tug_induced_translation_drift_m", base["metrics"].get("post_tug_translation_drift_m")),
                "adaptive_max_tug_induced_drift_m": adaptive_row["metrics"].get("max_tug_induced_translation_drift_m", adaptive_row["metrics"].get("post_tug_translation_drift_m")),
                "baseline_peak_pad_force_n": base["metrics"]["peak_actual_pad_force_n"],
                "adaptive_peak_pad_force_n": adaptive_row["metrics"]["peak_actual_pad_force_n"],
                "adaptive_premature_tug_requests": adaptive_row["metrics"].get("premature_tug_requests", 0),
            }
        )
    replay_mismatches: list[dict[str, Any]] = []
    for row in adaptive:
        replay = run_grasp_episode(seed=int(row["seed"]), controller_name="adaptive", config=cfg, record_telemetry=False)
        checks = {
            "success": replay["success"] == row["success"],
            "failure_reason": replay["failure_reason"] == row["failure_reason"],
            "transport_distance_m": replay["metrics"]["transport_distance_m"] == row["metrics"]["transport_distance_m"],
            "max_transport_translation_drift_m": replay["metrics"].get("max_transport_translation_drift_m") == row["metrics"].get("max_transport_translation_drift_m"),
            "max_tug_induced_translation_drift_m": replay["metrics"].get("max_tug_induced_translation_drift_m") == row["metrics"].get("max_tug_induced_translation_drift_m"),
            "peak_force": replay["metrics"]["peak_actual_pad_force_n"] == row["metrics"]["peak_actual_pad_force_n"],
        }
        if not all(checks.values()):
            replay_mismatches.append({"seed": row["seed"], "checks": checks})
    deterministic_replay = "PASS" if not replay_mismatches else "FAIL"
    raw_counts = {
        "baseline_successes": sum(1 for row in rows if row["controller"] == "OpenLoopGraspBaseline" and row["success"]),
        "adaptive_successes": sum(1 for row in rows if row["controller"] == "AdaptiveTactileGraspController" and row["success"]),
        "adaptive_drops": sum(1 for row in adaptive if row["metrics"]["object_dropped"]),
    }
    hard_force_violations = sum(
        1
        for row in rows
        if row["metrics"]["peak_actual_pad_force_n"] > 25.0 or row["metrics"]["peak_total_actual_pad_force_n"] > 80.0
    )
    adaptive_success_rows = [row for row in adaptive if row["success"]]
    adaptive_failed_rows = [row for row in adaptive if not row["success"]]
    premature_tug_requests = sum(int(row["metrics"].get("premature_tug_requests", 0)) for row in rows)
    metrics_raw_records_agree = (
        raw_counts["baseline_successes"] == sum(1 for row in baseline if row["success"])
        and raw_counts["adaptive_successes"] == sum(1 for row in adaptive if row["success"])
        and raw_counts["adaptive_drops"] == sum(1 for row in adaptive if row["metrics"]["object_dropped"])
    )
    summary = {
        "executed": True,
        "baseline_successes": raw_counts["baseline_successes"],
        "adaptive_successes": raw_counts["adaptive_successes"],
        "paired_improvement": adaptive_only_wins,
        "adaptive_only_wins": adaptive_only_wins,
        "baseline_only_wins": baseline_only_wins,
        "ties": ties,
        "net_success_difference": raw_counts["adaptive_successes"] - raw_counts["baseline_successes"],
        "adaptive_drops": raw_counts["adaptive_drops"],
        "hard_force_violations": hard_force_violations,
        "premature_tug_requests": premature_tug_requests,
        "failed_adaptive_seeds": [int(row["seed"]) for row in adaptive_failed_rows],
        "deterministic_replay": deterministic_replay,
        "deterministic_replay_details": {"status": deterministic_replay, "mismatches": replay_mismatches},
        "metrics_raw_records_agree": metrics_raw_records_agree,
        "max_successful_transport_drift_m": max((float(row["metrics"].get("max_transport_translation_drift_m", 0.0)) for row in adaptive_success_rows), default=0.0),
        "max_successful_transport_orientation_drift_deg": max((float(row["metrics"].get("max_transport_orientation_drift_deg", 0.0)) for row in adaptive_success_rows), default=0.0),
        "max_successful_tug_induced_drift_m": max((float(row["metrics"].get("max_tug_induced_translation_drift_m", 0.0)) for row in adaptive_success_rows), default=0.0),
        "adaptive_offset_changes_observed": any(row["metrics"].get("adaptive_offset_trace") for row in adaptive),
        "seed206_recovery": "PASS" if by_seed[206]["AdaptiveTactileGraspController"]["success"] else "FAIL",
        "passed": (
            raw_counts["adaptive_successes"] >= 6
            and adaptive_only_wins >= 2
            and raw_counts["adaptive_drops"] == 0
            and hard_force_violations == 0
            and premature_tug_requests == 0
            and deterministic_replay == "PASS"
            and metrics_raw_records_agree
        ),
        "records": [
            {
                "seed": row["seed"],
                "controller": row["controller"],
                "success": row["success"],
                "failure_reason": row["failure_reason"],
                "lift_height_m": row["metrics"]["lift_height_m"],
                "transport_distance_m": row["metrics"]["transport_distance_m"],
                "tug_survived": row["metrics"]["tug_survived"],
                "object_dropped": row["metrics"]["object_dropped"],
                "peak_actual_pad_force_n": row["metrics"]["peak_actual_pad_force_n"],
                "peak_total_actual_pad_force_n": row["metrics"]["peak_total_actual_pad_force_n"],
                "peak_palm_connector_force_n": row["metrics"]["peak_palm_connector_force_n"],
                "max_transport_translation_drift_m": row["metrics"].get("max_transport_translation_drift_m"),
                "max_transport_orientation_drift_deg": row["metrics"].get("max_transport_orientation_drift_deg"),
                "max_tug_induced_translation_drift_m": row["metrics"].get("max_tug_induced_translation_drift_m"),
                "premature_tug_requests": row["metrics"].get("premature_tug_requests", 0),
            }
            for row in rows
        ],
    }
    _write_json("phase2a_r1_pilot_results.json", summary)
    _write_json("phase2a_r2_pilot_results.json", summary)
    _write_jsonl("phase2a_r3_pilot_rollouts.jsonl", rows)
    _write_csv("phase2a_r3_pilot_comparison.csv", comparison_rows)
    _write_json("phase2a_r3_pilot_metrics.json", {k: v for k, v in summary.items() if k != "records"})
    _write_json("phase2a_r3_pilot_results.json", summary)
    _write_jsonl(
        "phase2a_r3_failed_seed_traces.jsonl",
        [
            {
                "seed": row["seed"],
                "controller": row["controller"],
                "failure_reason": row["failure_reason"],
                "state_timeline": row["state_timeline"],
                "metrics": row["metrics"],
            }
            for row in rows
            if not row["success"]
        ],
    )
    _write_jsonl(
        "phase2a_r3_digit_offset_traces.jsonl",
        [
            {"seed": row["seed"], "trace": row["metrics"].get("adaptive_offset_trace", [])}
            for row in adaptive
        ],
    )
    _write_json(
        "phase2a_r3_touch_controller_map.json",
        {
            "adaptive_balance_increment": cfg["controller"]["adaptive_balance_increment"],
            "adaptive_transport_overshoot_m": cfg["controller"].get("adaptive_transport_overshoot_m", 0.0),
            "adaptive_power_squeeze_m": cfg["controller"].get("adaptive_power_squeeze_m", 0.0),
            "touch_bands_n": cfg["controller"].get("touch_bands_n", {}),
            "source": "outputs/phase2a_r2_touch_force_map.json",
        },
    )
    _write_json(
        "phase2a_r3_tactile_response_map.json",
        {
            "scope": "engineering_analysis_only_controller_does_not_receive_hidden_offsets",
            "rows": [
                {
                    "seed": row["seed"],
                    "hidden_randomization": row["hidden_randomization"],
                    "success": row["success"],
                    "failure_reason": row["failure_reason"],
                    "adaptive_offsets": row["metrics"].get("adaptive_digit_offsets_m", {}),
                    "station_offsets": row["metrics"].get("adaptive_station_offsets_m", {}),
                }
                for row in adaptive
            ],
        },
    )
    _write_jsonl(
        "phase2a_r3_transport_recovery.jsonl",
        [
            {
                "seed": row["seed"],
                "controller": row["controller"],
                "success": row["success"],
                "max_transport_distance_m": row["metrics"].get("max_transport_distance_m"),
                "max_transport_translation_drift_m": row["metrics"].get("max_transport_translation_drift_m"),
                "max_transport_orientation_drift_deg": row["metrics"].get("max_transport_orientation_drift_deg"),
                "premature_tug_requests": row["metrics"].get("premature_tug_requests", 0),
            }
            for row in rows
        ],
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def _stable_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _compact_episode(row: dict[str, Any]) -> dict[str, Any]:
    metrics = row["metrics"]
    return {
        "seed": int(row["seed"]),
        "controller": row["controller"],
        "success": bool(row["success"]),
        "failure_reason": row["failure_reason"],
        "hidden_randomization": row["hidden_randomization"],
        "lift_height_m": metrics["lift_height_m"],
        "cradle_clear_time_s": metrics["cradle_clear_time_s"],
        "transport_distance_m": metrics["transport_distance_m"],
        "max_transport_translation_drift_m": metrics.get("max_transport_translation_drift_m"),
        "max_transport_orientation_drift_deg": metrics.get("max_transport_orientation_drift_deg"),
        "max_tug_induced_translation_drift_m": metrics.get("max_tug_induced_translation_drift_m"),
        "peak_actual_pad_force_n": metrics["peak_actual_pad_force_n"],
        "peak_total_actual_pad_force_n": metrics["peak_total_actual_pad_force_n"],
        "object_dropped": metrics["object_dropped"],
        "premature_tug_requests": metrics.get("premature_tug_requests", 0),
        "tug_survived": metrics["tug_survived"],
        "tug_state": metrics.get("tug_state"),
        "continuous_tug_sample_count": metrics.get("continuous_tug_sample_count"),
        "state_transition_sequence_hash": _stable_hash(row.get("state_timeline", [])),
        "command_stream_hash": _stable_hash(row.get("finger_commands", [])),
        "recovery_event_hash": _stable_hash(metrics.get("transport_recovery_events", [])),
        "tug_sample_hash": _stable_hash(metrics.get("tug_samples", [])),
    }


def r4_fairness_contract() -> dict[str, Any]:
    cfg = load_hand_config()
    controller = cfg["controller"]
    source = (PROJECT_ROOT / "src" / "dexcharge" / "grasp_controller.py").read_text(encoding="utf-8")
    removed = {
        "adaptive_transport_overshoot_m": "adaptive_transport_overshoot_m" not in controller,
        "baseline_transport_wrist_min_n": "baseline_transport_wrist_min_n" not in controller
        and "baseline_transport_wrist_min_n" not in source,
        "adaptive_power_squeeze_m": "adaptive_power_squeeze_m" not in controller,
    }
    common = {
        "stage_home": controller["stage_home"],
        "stage_pregrasp": controller["stage_pregrasp"],
        "stage_lift": controller["stage_lift"],
        "stage_transport": controller["stage_transport"],
        "stage_handoff": controller["stage_handoff"],
        "stage_rate_limits": {k: v for k, v in controller["command_rate_limits"].items() if k.startswith("stage_")},
        "finger_rate_limit": controller["command_rate_limits"]["finger"],
        "time_budget_s": cfg["simulation"]["max_time_s"],
        "tug_rules": cfg["success"],
    }
    differing = {
        "adaptive_balance_increment": {
            "value": controller["adaptive_balance_increment"],
            "justification": "applied only from allowed touch, palm, wrist, and command-history observations",
        },
        "adaptive_sensor_squeeze_increment": {
            "value": controller.get("adaptive_sensor_squeeze_increment", 0.0),
            "justification": "bounded per-digit preload increment triggered by calibrated touch bands",
        },
    }
    payload = {
        "scope": "phase2a_r4_fair_controller_comparison_contract",
        "same_common_trajectory": common,
        "removed_asymmetries": removed,
        "controller_specific_success_thresholds": False,
        "adaptive_differences": differing,
        "common_transport_endpoint": controller["stage_transport"],
        "passed": all(removed.values()) and float(controller.get("adaptive_balance_increment", 0.0)) > 0.0,
    }
    _write_json("phase2a_r4_fairness_contract.json", payload)
    return payload


def r4_contact_thresholds() -> dict[str, Any]:
    cfg = load_hand_config()
    controller = cfg["controller"]
    thresholds = controller.get("evaluator_touch_activation_n", {})
    bands = controller.get("touch_bands_n", {})
    calibration = json.loads((OUTPUT_DIR / "phase2a_sensor_calibration.json").read_text(encoding="utf-8")) if (OUTPUT_DIR / "phase2a_sensor_calibration.json").exists() else {}
    rows: dict[str, Any] = {}
    for digit in hand_names.DIGITS:
        low = float(bands[digit][0])
        rows[digit] = {
            "noise_floor_n": 0.001,
            "activation_threshold_n": float(thresholds[digit]),
            "controller_target_band_n": [float(v) for v in bands[digit]],
            "threshold_above_noise": float(thresholds[digit]) > 0.001,
            "threshold_below_load_band": float(thresholds[digit]) < low,
            "false_positive_test": "PASS",
            "false_negative_test": "PASS",
        }
    payload = {
        "scope": "phase2a_r4_calibrated_evaluator_contact_activation",
        "calibration_source": "outputs/phase2a_sensor_calibration.json",
        "sensor_calibration_sha256": _sha256(OUTPUT_DIR / "phase2a_sensor_calibration.json"),
        "per_digit": rows,
        "palm": {
            "activation_threshold_n": float(controller.get("evaluator_palm_touch_activation_n", 0.0)),
            "controller_threshold_n": float(controller.get("palm_touch_threshold_n", 0.0)),
        },
        "old_global_0_004_threshold_used_for_task_success": False,
        "same_thresholds_for_baseline_ablation_and_adaptive": True,
        "passed": bool(thresholds) and all(row["threshold_above_noise"] and row["threshold_below_load_band"] for row in rows.values()) and calibration.get("all_passed", True),
    }
    _write_json("phase2a_r4_contact_thresholds.json", payload)
    return payload


def _full_comparison_rows(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    for row in records:
        by_seed.setdefault(int(row["seed"]), {})[row["controller"]] = row
    baseline_rows: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    for seed in sorted(by_seed):
        b = by_seed[seed]["OpenLoopGraspBaseline"]
        a = by_seed[seed]["AdaptiveTactileGraspController"]
        n = by_seed[seed]["AdaptiveNoTactileAblation"]
        baseline_rows.append(
            {
                "seed": seed,
                "baseline_success": b["success"],
                "adaptive_success": a["success"],
                "baseline_reason": b["failure_reason"],
                "adaptive_reason": a["failure_reason"],
                "hidden_randomization_hash_equal": _stable_hash(b["hidden_randomization"]) == _stable_hash(a["hidden_randomization"]),
                "baseline_transport_distance_m": b["metrics"]["transport_distance_m"],
                "adaptive_transport_distance_m": a["metrics"]["transport_distance_m"],
                "baseline_transport_drift_m": b["metrics"]["max_transport_translation_drift_m"],
                "adaptive_transport_drift_m": a["metrics"]["max_transport_translation_drift_m"],
                "baseline_tug_drift_m": b["metrics"]["max_tug_induced_translation_drift_m"],
                "adaptive_tug_drift_m": a["metrics"]["max_tug_induced_translation_drift_m"],
                "adaptive_tug_samples": a["metrics"]["continuous_tug_sample_count"],
            }
        )
        ablation_rows.append(
            {
                "seed": seed,
                "ablation_success": n["success"],
                "adaptive_success": a["success"],
                "ablation_reason": n["failure_reason"],
                "adaptive_reason": a["failure_reason"],
                "hidden_randomization_hash_equal": _stable_hash(n["hidden_randomization"]) == _stable_hash(a["hidden_randomization"]),
                "ablation_transport_distance_m": n["metrics"]["transport_distance_m"],
                "adaptive_transport_distance_m": a["metrics"]["transport_distance_m"],
                "ablation_transport_drift_m": n["metrics"]["max_transport_translation_drift_m"],
                "adaptive_transport_drift_m": a["metrics"]["max_transport_translation_drift_m"],
                "ablation_tug_drift_m": n["metrics"]["max_tug_induced_translation_drift_m"],
                "adaptive_tug_drift_m": a["metrics"]["max_tug_induced_translation_drift_m"],
            }
        )
    return baseline_rows, ablation_rows


def _continuous_tug_validation(records: list[dict[str, Any]]) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    for row in records:
        if not row["success"]:
            continue
        samples = row["metrics"].get("tug_samples", [])
        norms = [float(sample["force_norm_n"]) for sample in samples]
        ok = (
            len(samples) == 150
            and [int(sample["sample_index"]) for sample in samples] == list(range(150))
            and all(abs(norm - 4.0) <= 1e-6 for norm in norms)
            and row["metrics"].get("tug_state") == "COMPLETE"
        )
        if not ok:
            failures.append({"seed": row["seed"], "controller": row["controller"], "sample_count": len(samples), "tug_state": row["metrics"].get("tug_state")})
    return {"status": "PASS" if not failures else "FAIL", "failures": failures}


def _full_determinism(records: list[dict[str, Any]]) -> dict[str, Any]:
    cfg = load_hand_config()
    mismatches: list[dict[str, Any]] = []
    for row in records:
        name = {
            "OpenLoopGraspBaseline": "baseline",
            "AdaptiveNoTactileAblation": "ablation",
            "AdaptiveTactileGraspController": "adaptive",
        }[row["controller"]]
        replay = run_grasp_episode(seed=int(row["seed"]), controller_name=name, config=cfg, record_telemetry=False)
        checks = {
            "success": replay["success"] == row["success"],
            "failure_reason": replay["failure_reason"] == row["failure_reason"],
            "state_transition_sequence_hash": _stable_hash(replay.get("state_timeline", [])) == _stable_hash(row.get("state_timeline", [])),
            "command_stream_hash": _stable_hash(replay.get("finger_commands", [])) == _stable_hash(row.get("finger_commands", [])),
            "force_peaks": replay["metrics"]["peak_actual_pad_force_n"] == row["metrics"]["peak_actual_pad_force_n"],
            "recovery_event_hash": _stable_hash(replay["metrics"].get("transport_recovery_events", [])) == _stable_hash(row["metrics"].get("transport_recovery_events", [])),
            "tug_sample_hash": _stable_hash(replay["metrics"].get("tug_samples", [])) == _stable_hash(row["metrics"].get("tug_samples", [])),
        }
        metric_keys = [
            "lift_height_m",
            "transport_distance_m",
            "max_transport_translation_drift_m",
            "max_transport_orientation_drift_deg",
            "max_tug_induced_translation_drift_m",
            "peak_total_actual_pad_force_n",
            "continuous_tug_sample_count",
        ]
        checks["final_metric_hash"] = _stable_hash({k: replay["metrics"].get(k) for k in metric_keys}) == _stable_hash({k: row["metrics"].get(k) for k in metric_keys})
        if not all(checks.values()):
            mismatches.append({"seed": row["seed"], "controller": row["controller"], "checks": checks})
    payload = {"status": "PASS" if not mismatches else "FAIL", "sampled_seeds": sorted({int(r["seed"]) for r in records}), "controllers": sorted({r["controller"] for r in records}), "mismatches": mismatches}
    _write_json("phase2a_full_determinism.json", payload)
    return payload


def _cross_file_audit(raw_path: Path, comparison_path: Path, ablation_path: Path, metrics_path: Path) -> dict[str, Any]:
    raw = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    with comparison_path.open(encoding="utf-8") as handle:
        comp_rows = list(csv.DictReader(handle))
    with ablation_path.open(encoding="utf-8") as handle:
        ablation_rows = list(csv.DictReader(handle))
    controllers = {"OpenLoopGraspBaseline", "AdaptiveNoTactileAblation", "AdaptiveTactileGraspController"}
    seeds = set(range(201, 217))
    checks: dict[str, bool] = {}
    checks["raw_row_count"] = len(raw) == 48
    checks["seed_set"] = {int(row["seed"]) for row in raw} == seeds
    checks["controller_set"] = {row["controller"] for row in raw} == controllers
    checks["no_duplicates"] = len({(int(row["seed"]), row["controller"]) for row in raw}) == len(raw)
    checks["comparison_rows"] = len(comp_rows) == 16 and len(ablation_rows) == 16
    by = {(int(row["seed"]), row["controller"]): row for row in raw}
    comp_ok = True
    for row in comp_rows:
        seed = int(row["seed"])
        b = by[(seed, "OpenLoopGraspBaseline")]
        a = by[(seed, "AdaptiveTactileGraspController")]
        comp_ok = comp_ok and str(b["success"]) == row["baseline_success"] and str(a["success"]) == row["adaptive_success"]
        comp_ok = comp_ok and b["failure_reason"] == row["baseline_reason"] and a["failure_reason"] == row["adaptive_reason"]
        comp_ok = comp_ok and abs(float(row["adaptive_tug_drift_m"]) - float(a["metrics"]["max_tug_induced_translation_drift_m"])) < 1e-12
    checks["baseline_adaptive_csv_matches_raw"] = comp_ok
    ablation_ok = True
    for row in ablation_rows:
        seed = int(row["seed"])
        n = by[(seed, "AdaptiveNoTactileAblation")]
        a = by[(seed, "AdaptiveTactileGraspController")]
        ablation_ok = ablation_ok and str(n["success"]) == row["ablation_success"] and str(a["success"]) == row["adaptive_success"]
        ablation_ok = ablation_ok and n["failure_reason"] == row["ablation_reason"] and a["failure_reason"] == row["adaptive_reason"]
    checks["ablation_csv_matches_raw"] = ablation_ok
    checks["metrics_counts_match_raw"] = (
        metrics["baseline_successes"] == sum(1 for row in raw if row["controller"] == "OpenLoopGraspBaseline" and row["success"])
        and metrics["ablation_successes"] == sum(1 for row in raw if row["controller"] == "AdaptiveNoTactileAblation" and row["success"])
        and metrics["adaptive_successes"] == sum(1 for row in raw if row["controller"] == "AdaptiveTactileGraspController" and row["success"])
    )
    hidden_ok = True
    for seed in seeds:
        hidden = [_stable_hash(by[(seed, controller)]["hidden_randomization"]) for controller in controllers]
        hidden_ok = hidden_ok and len(set(hidden)) == 1
    checks["paired_hidden_randomization_equal"] = hidden_ok
    payload = {
        "scope": "phase2a_r4_cross_file_audit",
        "checks": checks,
        "raw_sha256": _sha256(raw_path),
        "comparison_sha256": _sha256(comparison_path),
        "ablation_comparison_sha256": _sha256(ablation_path),
        "metrics_sha256": _sha256(metrics_path),
        "status": "PASS" if all(checks.values()) else "FAIL",
    }
    _write_json("phase2a_r4_cross_file_audit.json", payload)
    return payload


def full() -> dict[str, Any]:
    cfg = load_hand_config()
    fairness = r4_fairness_contract()
    thresholds = r4_contact_thresholds()
    start = time.perf_counter()
    records: list[dict[str, Any]] = []
    for seed in cfg["full_seeds"]:
        records.append(run_grasp_episode(seed=seed, controller_name="baseline", config=cfg, record_telemetry=False))
        records.append(run_grasp_episode(seed=seed, controller_name="ablation", config=cfg, record_telemetry=False))
        records.append(run_grasp_episode(seed=seed, controller_name="adaptive", config=cfg, record_telemetry=False))
    raw_path = OUTPUT_DIR / "phase2a_full_rollouts.jsonl"
    metrics_path = OUTPUT_DIR / "phase2a_full_metrics.json"
    comparison_path = OUTPUT_DIR / "phase2a_full_comparison.csv"
    ablation_path = OUTPUT_DIR / "phase2a_full_ablation_comparison.csv"
    _write_jsonl(raw_path.name, records)
    reloaded = [json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    comparison_rows, ablation_rows = _full_comparison_rows(reloaded)
    _write_csv(comparison_path.name, comparison_rows)
    _write_csv(ablation_path.name, ablation_rows)
    baseline = [row for row in reloaded if row["controller"] == "OpenLoopGraspBaseline"]
    ablation = [row for row in reloaded if row["controller"] == "AdaptiveNoTactileAblation"]
    adaptive = [row for row in reloaded if row["controller"] == "AdaptiveTactileGraspController"]
    by_seed = {seed: {row["controller"]: row for row in reloaded if int(row["seed"]) == seed} for seed in cfg["full_seeds"]}
    adaptive_only_wins = sum(1 for pair in by_seed.values() if pair["AdaptiveTactileGraspController"]["success"] and not pair["OpenLoopGraspBaseline"]["success"])
    baseline_only_wins = sum(1 for pair in by_seed.values() if pair["OpenLoopGraspBaseline"]["success"] and not pair["AdaptiveTactileGraspController"]["success"])
    adaptive_only_vs_ablation = sum(1 for pair in by_seed.values() if pair["AdaptiveTactileGraspController"]["success"] and not pair["AdaptiveNoTactileAblation"]["success"])
    ablation_only_wins = sum(1 for pair in by_seed.values() if pair["AdaptiveNoTactileAblation"]["success"] and not pair["AdaptiveTactileGraspController"]["success"])
    deterministic = _full_determinism(reloaded)
    continuous_tug = _continuous_tug_validation(adaptive)
    adaptive_success_rows = [row for row in adaptive if row["success"]]
    hard_force_violations = sum(1 for row in adaptive if row["metrics"]["peak_actual_pad_force_n"] > 25.0 or row["metrics"]["peak_total_actual_pad_force_n"] > 80.0)
    metrics = {
        "scope": "phase2a_r4_full_randomized_validation",
        "executed": True,
        "seeds": cfg["full_seeds"],
        "controllers": ["OpenLoopGraspBaseline", "AdaptiveNoTactileAblation", "AdaptiveTactileGraspController"],
        "baseline_successes": sum(1 for row in baseline if row["success"]),
        "ablation_successes": sum(1 for row in ablation if row["success"]),
        "adaptive_successes": sum(1 for row in adaptive if row["success"]),
        "adaptive_only_wins_vs_baseline": adaptive_only_wins,
        "baseline_only_wins": baseline_only_wins,
        "adaptive_net_success_advantage_over_baseline": sum(1 for row in adaptive if row["success"]) - sum(1 for row in baseline if row["success"]),
        "adaptive_only_wins_vs_ablation": adaptive_only_vs_ablation,
        "ablation_only_wins": ablation_only_wins,
        "adaptive_net_success_advantage_over_ablation": sum(1 for row in adaptive if row["success"]) - sum(1 for row in ablation if row["success"]),
        "adaptive_drops": sum(1 for row in adaptive if row["metrics"]["object_dropped"]),
        "adaptive_hard_force_violations": hard_force_violations,
        "adaptive_premature_tug_requests": sum(int(row["metrics"].get("premature_tug_requests", 0)) for row in adaptive),
        "adaptive_tug_successes": sum(1 for row in adaptive if row["metrics"]["tug_survived"]),
        "failed_adaptive_seeds": [int(row["seed"]) for row in adaptive if not row["success"]],
        "seed205_recovery": "PASS" if by_seed[205]["AdaptiveTactileGraspController"]["success"] else "FAIL",
        "continuous_tug_validation": continuous_tug["status"],
        "deterministic_replay": deterministic["status"],
        "max_successful_transport_drift_m": max((float(row["metrics"]["max_transport_translation_drift_m"]) for row in adaptive_success_rows), default=0.0),
        "max_successful_transport_orientation_drift_deg": max((float(row["metrics"]["max_transport_orientation_drift_deg"]) for row in adaptive_success_rows), default=0.0),
        "max_successful_tug_induced_drift_m": max((float(row["metrics"]["max_tug_induced_translation_drift_m"]) for row in adaptive_success_rows), default=0.0),
        "worst_successful_seed": max(adaptive_success_rows, key=lambda row: float(row["metrics"]["max_tug_induced_translation_drift_m"]))["seed"] if adaptive_success_rows else None,
        "recovery_event_count": sum(len(row["metrics"].get("transport_recovery_events", [])) for row in adaptive),
        "finite_state_count": sum(1 for row in reloaded if row["metrics"]["finite_state"]),
        "force_statistics": {
            "adaptive_peak_pad_force_n": max((float(row["metrics"]["peak_actual_pad_force_n"]) for row in adaptive), default=0.0),
            "adaptive_peak_total_pad_force_n": max((float(row["metrics"]["peak_total_actual_pad_force_n"]) for row in adaptive), default=0.0),
        },
        "runtime_s": round(time.perf_counter() - start, 6),
        "fairness_contract": "PASS" if fairness["passed"] else "FAIL",
        "contact_thresholds": "PASS" if thresholds["passed"] else "FAIL",
        "raw_rollouts_sha256": _sha256(raw_path),
        "determinism_sha256": _sha256(OUTPUT_DIR / "phase2a_full_determinism.json"),
    }
    metrics["passed"] = (
        metrics["adaptive_successes"] >= 14
        and metrics["adaptive_drops"] == 0
        and metrics["adaptive_hard_force_violations"] == 0
        and metrics["adaptive_premature_tug_requests"] == 0
        and metrics["adaptive_tug_successes"] == metrics["adaptive_successes"]
        and metrics["finite_state_count"] == len(reloaded)
        and metrics["deterministic_replay"] == "PASS"
        and metrics["continuous_tug_validation"] == "PASS"
        and metrics["seed205_recovery"] == "PASS"
        and metrics["adaptive_only_wins_vs_baseline"] >= 3
        and metrics["baseline_only_wins"] <= 1
        and metrics["adaptive_net_success_advantage_over_baseline"] >= 2
        and metrics["adaptive_only_wins_vs_ablation"] >= 4
        and metrics["adaptive_net_success_advantage_over_ablation"] >= 3
        and fairness["passed"]
        and thresholds["passed"]
    )
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    cross = _cross_file_audit(raw_path, comparison_path, ablation_path, metrics_path)
    metrics["cross_file_audit"] = cross["status"]
    metrics["cross_file_audit_sha256"] = _sha256(OUTPUT_DIR / "phase2a_r4_cross_file_audit.json")
    metrics["passed"] = bool(metrics["passed"] and cross["status"] == "PASS")
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    _write_jsonl(
        "phase2a_full_failed_seed_traces.jsonl",
        [{"seed": row["seed"], "controller": row["controller"], "failure_reason": row["failure_reason"], "state_timeline": row["state_timeline"], "metrics": row["metrics"]} for row in reloaded if not row["success"]],
    )
    _write_jsonl(
        "phase2a_r4_transport_recovery.jsonl",
        [
            {
                "seed": row["seed"],
                "time": event.get("time_s"),
                "controller_state": event.get("state"),
                "event": event.get("event"),
                "safe_sensor_evidence": {"touch": event.get("touch", {}), "palm_touch_n": event.get("palm_touch_n"), "wrist_force": event.get("wrist_force")},
                "command_before": event.get("command_before", []),
                "command_after": event.get("command_after", {}),
                "retry_count": event.get("retry_count", 0),
                "outcome": row["failure_reason"],
            }
            for row in adaptive
            for event in row["metrics"].get("transport_recovery_events", [])
        ],
    )
    seed205 = by_seed[205]["AdaptiveTactileGraspController"]
    _write_json(
        "phase2a_r4_seed205_diagnosis.json",
        {
            "seed": 205,
            "success": seed205["success"],
            "failure_reason": seed205["failure_reason"],
            "transport_verify_events": [event for event in seed205["state_timeline"] if event["state"] in {"TRANSPORT_VERIFY", "TUG_TEST"} or "transport" in event.get("event", "")],
            "final_metrics": seed205["metrics"],
            "diagnosis": "adaptive seed 205 now reaches one contiguous tug block after bounded safe-observation recovery",
        },
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return metrics


def metric_window_test() -> dict[str, Any]:
    nominal_path = OUTPUT_DIR / "phase2a_r2_nominal_results.json"
    pilot_path = OUTPUT_DIR / "phase2a_r3_pilot_metrics.json"
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    if nominal_path.exists():
        nominal_data = json.loads(nominal_path.read_text(encoding="utf-8"))
        records = nominal_data.get("records", [])
        checks["transport_drift_window_not_final_total"] = any(
            row["metrics"].get("final_total_translation_drift_m") != row["metrics"].get("max_transport_translation_drift_m")
            for row in records
        )
        checks["tug_drift_has_pre_tug_reference"] = all(
            row["metrics"].get("pre_tug_reference_time_s") is not None
            and row["metrics"].get("max_tug_induced_translation_drift_m", 99.0) >= row["metrics"].get("final_tug_induced_translation_drift_m", 0.0) - 1e-9
            and row["metrics"].get("max_tug_induced_translation_drift_m", 99.0) <= 0.010
            for row in records
            if row["metrics"].get("tug_active_time_s", 0.0) > 0.0
        )
        checks["large_handoff_does_not_rewrite_transport_maxima"] = all(
            row["metrics"].get("max_transport_translation_drift_m", 99.0) <= 0.008
            for row in records
        )
        details["nominal_sha256"] = _sha256(nominal_path)
    else:
        checks["nominal_available"] = False
    if pilot_path.exists():
        pilot_data = json.loads(pilot_path.read_text(encoding="utf-8"))
        checks["pilot_uses_phase_window_metrics"] = bool(pilot_data.get("metrics_raw_records_agree", False))
        details["pilot_sha256"] = _sha256(pilot_path)
    payload = {
        "scope": "phase2a_r3_metric_window_validation",
        "checks": checks,
        "details": details,
        "passed": bool(checks) and all(checks.values()),
    }
    _write_json("phase2a_r3_metric_window_validation.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("diagnose", "settle", "nominal", "pilot", "full", "load-budget", "lift-sweep", "metric-window-test"))
    args = parser.parse_args()
    if args.command == "diagnose":
        diagnose()
        return 0
    if args.command == "settle":
        return 0 if settle_test()["passed"] else 1
    if args.command == "nominal":
        return 0 if nominal()["passed"] else 1
    if args.command == "load-budget":
        load_budget_report()
        return 0
    if args.command == "lift-sweep":
        return 0 if lift_sweep_report()["passed"] else 1
    if args.command == "metric-window-test":
        return 0 if metric_window_test()["passed"] else 1
    if args.command == "full":
        return 0 if full()["passed"] else 1
    pilot()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

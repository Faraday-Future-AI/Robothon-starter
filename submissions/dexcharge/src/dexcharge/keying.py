from __future__ import annotations

import hashlib
import json
import math
import subprocess
from typing import Any

import mujoco

from .config import Phase1Config, REPO_ROOT
from .contact_audit import rollout_contact_audit
from .episode import run_episode
from .scene import NORMAL_SCENE, WRONG_KEY_SCENE, Perturbation, load_model, model_counts


BASE_COMMIT = "908d7696d21fed370c8a89a77af47e23b6f9987a"
MIN_INSERTION_DEPTH_M = 0.032
PREVIOUS_WRONG_KEY_BLOCK = {
    "name": "socket_wrong_key_block",
    "x": (0.018 - 0.018, 0.018 + 0.018),
    "y": (-0.0065 - 0.0013, -0.0065 + 0.0013),
    "z": (-0.0128 - 0.0012, -0.0128 + 0.0012),
}


def _geom_names(model: mujoco.MjModel) -> list[str]:
    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, idx) or f"<geom:{idx}>" for idx in range(model.ngeom)]


def geom_name_hash(model: mujoco.MjModel) -> str:
    return hashlib.sha256("\n".join(_geom_names(model)).encode("utf-8")).hexdigest()


def variant_structure(perturbation: Perturbation | None = None) -> dict[str, Any]:
    normal = load_model(perturbation, NORMAL_SCENE)
    wrong = load_model(perturbation, WRONG_KEY_SCENE)
    normal_names = _geom_names(normal)
    wrong_names = _geom_names(wrong)
    return {
        "same_geometry_as_normal": normal_names == wrong_names and model_counts(normal) == model_counts(wrong),
        "normal_model_counts": model_counts(normal),
        "wrong_key_model_counts": model_counts(wrong),
        "normal_geom_name_hash": geom_name_hash(normal),
        "wrong_key_geom_name_hash": geom_name_hash(wrong),
        "added_geom_names": sorted(set(wrong_names) - set(normal_names)),
        "removed_geom_names": sorted(set(normal_names) - set(wrong_names)),
        "diagnostic_block_geom_names": [name for name in wrong_names if "diagnostic_block" in name],
    }


def _box_bounds(model: mujoco.MjModel, geom_name: str) -> dict[str, tuple[float, float]]:
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
    if geom_id < 0:
        raise KeyError(geom_name)
    pos = model.geom_pos[geom_id]
    size = model.geom_size[geom_id]
    return {
        "x": (float(pos[0] - size[0]), float(pos[0] + size[0])),
        "y": (float(pos[1] - size[1]), float(pos[1] + size[1])),
        "z": (float(pos[2] - size[2]), float(pos[2] + size[2])),
    }


def _roll_bounds(bounds: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    return {
        "x": bounds["x"],
        "y": (-bounds["y"][1], -bounds["y"][0]),
        "z": (-bounds["z"][1], -bounds["z"][0]),
    }


def _interval_overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def _interval_gap(a: tuple[float, float], b: tuple[float, float]) -> float:
    if a[1] < b[0]:
        return b[0] - a[1]
    if b[1] < a[0]:
        return a[0] - b[1]
    return 0.0


def _bounds_mm(bounds: dict[str, tuple[float, float]]) -> dict[str, list[float]]:
    return {axis: [round(1000.0 * values[0], 4), round(1000.0 * values[1], 4)] for axis, values in bounds.items()}


def _base_source_contains(path: str, token: str) -> bool:
    try:
        text = subprocess.check_output(["git", "show", f"{BASE_COMMIT}:submissions/dexcharge/{path}"], cwd=REPO_ROOT, text=True)
    except Exception:
        return False
    return token in text


def key_root_cause_report() -> dict[str, Any]:
    model = load_model()
    nose = _box_bounds(model, "connector_nose")
    key = _box_bounds(model, "connector_key_rail")
    inverted_key = _roll_bounds(key)
    old_block = PREVIOUS_WRONG_KEY_BLOCK
    old_overlap_y = _interval_overlap(inverted_key["y"], old_block["y"])
    old_overlap_z = _interval_overlap(inverted_key["z"], old_block["z"])
    old_gap_z = _interval_gap(inverted_key["z"], old_block["z"])
    throat = {
        "y": (-0.0122 + 0.0020, 0.0122 - 0.0020),
        "z": (-0.0122 + 0.0020, 0.0122 - 0.0020),
    }
    return {
        "connector_nose_yz_bounds_mm": {axis: _bounds_mm(nose)[axis] for axis in ("y", "z")},
        "connector_key_rail_yz_bounds_mm": {axis: _bounds_mm(key)[axis] for axis in ("y", "z")},
        "socket_final_throat_bounds_mm": _bounds_mm(throat),
        "key_rail_after_180deg_x_roll_yz_bounds_mm": {axis: _bounds_mm(inverted_key)[axis] for axis in ("y", "z")},
        "previous_socket_wrong_key_block_bounds_mm": _bounds_mm({axis: old_block[axis] for axis in ("x", "y", "z")}),
        "previous_block_overlap_with_inverted_key_mm": {
            "y": round(1000.0 * old_overlap_y, 4),
            "z": round(1000.0 * old_overlap_z, 4),
        },
        "previous_block_clearance_to_inverted_key_mm": {
            "z_gap": round(1000.0 * old_gap_z, 4),
        },
        "why_previous_feature_did_not_block": (
            "The old block had lateral overlap with the inverted key rail but sat below it; "
            f"the Z intervals had {1000.0 * old_gap_z:.3f} mm clearance instead of interference."
        ),
        "pre_phase1e_evaluator_ignored_roll": {
            "sensors_had_roll_error": _base_source_contains("src/dexcharge/sensors.py", "roll_error_deg"),
            "episode_success_checked_roll": _base_source_contains("src/dexcharge/episode.py", "max_roll_error_deg"),
        },
    }


def _blocking_pairs(pair_max: dict[str, float]) -> list[str]:
    return [
        pair for pair, force in sorted(pair_max.items(), key=lambda item: -item[1])
        if force > 1e-6 and "connector_key_rail" in pair and "socket_anti_rotation_rib" in pair
    ]


def key_geometry_report(cfg: Phase1Config) -> dict[str, Any]:
    model = load_model()
    key = _box_bounds(model, "connector_key_rail")
    inverted_key = _roll_bounds(key)
    rib = _box_bounds(model, "socket_anti_rotation_rib")
    correct_clearance = min(_interval_gap(key["y"], rib["y"]), _interval_gap(key["z"], rib["z"]))
    inverted_interference = min(_interval_overlap(inverted_key["y"], rib["y"]), _interval_overlap(inverted_key["z"], rib["z"]))
    correct_audit = rollout_contact_audit(
        perturbation=Perturbation(0, 0.0, 0.0, 0.0, 0.0),
        controller_name="tactile",
        config=cfg,
        max_time_s=8.0,
    )
    wrong_audit = rollout_contact_audit(
        perturbation=Perturbation(0, 0.0, 0.0, 0.0, 0.0),
        controller_name="tactile",
        config=cfg,
        max_time_s=8.0,
        scene_variant=WRONG_KEY_SCENE,
    )
    structure = variant_structure()
    return {
        "connector_key_rail_bounds_mm": _bounds_mm(key),
        "socket_anti_rotation_rib_bounds_mm": _bounds_mm(rib),
        "inverted_key_rail_bounds_mm": _bounds_mm(inverted_key),
        "correct_orientation_minimum_geometric_clearance_mm": round(1000.0 * correct_clearance, 4),
        "inverted_orientation_geometric_interference_mm": round(1000.0 * inverted_interference, 4),
        "target_correct_clearance_mm": 0.5,
        "target_inverted_interference_mm": 0.5,
        **structure,
        "correct_key_contact_pairs": {
            pair: force for pair, force in correct_audit["pair_max_force_n"].items()
            if "connector_key_rail" in pair or "socket_anti_rotation_rib" in pair
        },
        "wrong_key_blocking_pairs": _blocking_pairs(wrong_audit["pair_max_force_n"]),
        "wrong_key_contact_pairs": {
            pair: force for pair, force in wrong_audit["pair_max_force_n"].items()
            if "connector_key_rail" in pair or "socket_anti_rotation_rib" in pair
        },
    }


def _case_record(
    *,
    cfg: Phase1Config,
    orientation: str,
    seed: int,
    perturbation: Perturbation,
    repetition: int | None = None,
) -> dict[str, Any]:
    scene_variant = WRONG_KEY_SCENE if orientation == "wrong_180deg_roll" else None
    record = run_episode(
        seed=seed,
        controller_name="tactile",
        config=cfg,
        record_telemetry=False,
        perturbation_override=perturbation,
        scene_variant=scene_variant,
    )
    audit = rollout_contact_audit(
        perturbation=perturbation,
        controller_name="tactile",
        config=cfg,
        max_time_s=8.0,
        scene_variant=scene_variant,
    )
    blocking_pairs = _blocking_pairs(audit["pair_max_force_n"])
    metrics = record["final_metrics"]
    return {
        "orientation": orientation,
        "seed": seed,
        "repetition": repetition,
        "success": bool(record["success"]),
        "failure_reason": record["failure_reason"],
        "insertion_depth_m": metrics["insertion_depth_m"],
        "roll_error_deg": metrics["roll_error_deg"],
        "pitch_error_deg": metrics["pitch_error_deg"],
        "yaw_error_deg": metrics["yaw_error_deg"],
        "lateral_error_m": metrics["lateral_error_m"],
        "peak_contact_force_n": record["peak_contact_force_n"],
        "blocking_contact_pairs": blocking_pairs,
        "finite_state": record["finite_state"],
        "hard_force_violation": record["force_threshold_violation"],
    }


def run_key_selectivity(cfg: Phase1Config) -> dict[str, Any]:
    zero = Perturbation(0, 0.0, 0.0, 0.0, 0.0)
    from .scene import perturbation_from_seed

    cases: list[dict[str, Any]] = []
    for repetition in range(3):
        cases.append(_case_record(cfg=cfg, orientation="correct", seed=repetition, perturbation=zero, repetition=repetition))
    for seed in (101, 105):
        cases.append(_case_record(cfg=cfg, orientation="correct", seed=seed, perturbation=perturbation_from_seed(seed, cfg.perturbation)))
    for repetition in range(3):
        cases.append(_case_record(cfg=cfg, orientation="wrong_180deg_roll", seed=1000 + repetition, perturbation=zero, repetition=repetition))
    for seed in (101, 105):
        cases.append(_case_record(cfg=cfg, orientation="wrong_180deg_roll", seed=seed, perturbation=perturbation_from_seed(seed, cfg.perturbation)))

    correct_zero = [case for case in cases if case["orientation"] == "correct" and case["repetition"] is not None]
    wrong_zero = [case for case in cases if case["orientation"] == "wrong_180deg_roll" and case["repetition"] is not None]
    wrong_cases = [case for case in cases if case["orientation"] == "wrong_180deg_roll"]
    status = "PASS"
    failures: list[str] = []
    if sum(1 for case in correct_zero if case["success"]) != 3:
        failures.append("correct zero orientation is not 3/3")
    if sum(1 for case in wrong_zero if case["success"]) != 0:
        failures.append("wrong zero orientation is not 0/3")
    for case in wrong_cases:
        if float(case["insertion_depth_m"]) >= MIN_INSERTION_DEPTH_M:
            failures.append(f"wrong-key seed {case['seed']} reached insertion depth {case['insertion_depth_m']}")
        if abs(abs(float(case["roll_error_deg"])) - 180.0) > 5.0:
            failures.append(f"wrong-key seed {case['seed']} roll error is not near 180 deg")
        if not case["blocking_contact_pairs"]:
            failures.append(f"wrong-key seed {case['seed']} has no permanent key/rib blocking pair")
        if case["hard_force_violation"]:
            failures.append(f"wrong-key seed {case['seed']} has hard-force violation")
        if not case["finite_state"]:
            failures.append(f"wrong-key seed {case['seed']} is nonfinite")
    if failures:
        status = "FAIL"
    return {
        "status": status,
        "failure_reasons": failures,
        "correct_zero_successes": sum(1 for case in correct_zero if case["success"]),
        "wrong_zero_successes": sum(1 for case in wrong_zero if case["success"]),
        "wrong_key_max_depth_m": max(float(case["insertion_depth_m"]) for case in wrong_cases),
        "wrong_key_roll_error_deg_range": [
            min(float(case["roll_error_deg"]) for case in wrong_cases),
            max(float(case["roll_error_deg"]) for case in wrong_cases),
        ],
        "cases": cases,
    }


def wrong_key_negative_control(cfg: Phase1Config, perturbation: Perturbation) -> dict[str, Any]:
    record = run_episode(
        seed=int(perturbation.seed),
        controller_name="tactile",
        config=cfg,
        record_telemetry=False,
        perturbation_override=perturbation,
        scene_variant=WRONG_KEY_SCENE,
    )
    audit = rollout_contact_audit(
        perturbation=perturbation,
        controller_name="tactile",
        config=cfg,
        max_time_s=min(cfg.simulation.max_time_s, 8.0),
        scene_variant=WRONG_KEY_SCENE,
    )
    structure = variant_structure(perturbation)
    blocking_pairs = _blocking_pairs(audit["pair_max_force_n"])
    depth = float(record["final_metrics"]["insertion_depth_m"])
    task_success = bool(record["success"])
    negative_pass = (
        not task_success
        and depth < cfg.success.min_insertion_depth_m
        and bool(blocking_pairs)
        and bool(record["finite_state"])
        and not bool(record["force_threshold_violation"])
        and structure["same_geometry_as_normal"]
        and not structure["diagnostic_block_geom_names"]
    )
    return {
        "status": "PASS" if negative_pass else "FAIL",
        "task_success": task_success,
        "failure_reason": record["failure_reason"],
        "insertion_depth_m": round(depth, 8),
        "roll_error_deg": record["final_metrics"]["roll_error_deg"],
        "min_success_depth_m": cfg.success.min_insertion_depth_m,
        "scene_variant": WRONG_KEY_SCENE.name,
        "same_geometry_as_normal": structure["same_geometry_as_normal"],
        "normal_model_counts": structure["normal_model_counts"],
        "wrong_key_model_counts": structure["wrong_key_model_counts"],
        "normal_geom_name_hash": structure["normal_geom_name_hash"],
        "wrong_key_geom_name_hash": structure["wrong_key_geom_name_hash"],
        "added_geom_names": structure["added_geom_names"],
        "removed_geom_names": structure["removed_geom_names"],
        "diagnostic_block_geom_names": structure["diagnostic_block_geom_names"],
        "blocking_contact_pairs": blocking_pairs,
        "contact_evidence_pairs": blocking_pairs,
        "peak_contact_force_n": record["peak_contact_force_n"],
        "record": record,
        "contact_audit": {
            "peak_force_n": audit["peak_force_n"],
            "pair_max_force_n": audit["pair_max_force_n"],
            "peak_contact_rows": audit["peak_contact_rows"],
        },
    }

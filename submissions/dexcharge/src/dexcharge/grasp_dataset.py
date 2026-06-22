from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import PROJECT_ROOT
from .grasp_episode import load_hand_config, run_grasp_episode
from .grasp_recovery import full


OUTPUT_DIR = PROJECT_ROOT / "outputs"


def _load_rollouts() -> list[dict[str, Any]]:
    path = OUTPUT_DIR / "phase2a_full_rollouts.jsonl"
    if not path.exists():
        full()
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    if all(row.get("telemetry") for row in rows):
        return rows
    cfg = load_hand_config()
    telemetry_rows: list[dict[str, Any]] = []
    for row in rows:
        controller_name = {
            "OpenLoopGraspBaseline": "baseline",
            "AdaptiveNoTactileAblation": "ablation",
            "AdaptiveTactileGraspController": "adaptive",
        }[row["controller"]]
        telemetry_rows.append(
            run_grasp_episode(
                seed=int(row["seed"]),
                controller_name=controller_name,
                config=cfg,
                record_telemetry=True,
            )
        )
    return telemetry_rows


def build_dataset() -> dict[str, Any]:
    rows = _load_rollouts()
    observations: list[list[float]] = []
    actions: list[list[float]] = []
    labels: list[int] = []
    lift_labels: list[float] = []
    transport_labels: list[float] = []
    drift_labels: list[float] = []
    mass_metadata: list[float] = []
    friction_metadata: list[float] = []
    episode_ids: list[int] = []
    timestamps: list[float] = []
    controller_ids: list[int] = []
    for episode_id, row in enumerate(rows):
        telemetry = row.get("telemetry", [])
        commands = row.get("finger_commands", [])
        command_by_time = {round(float(cmd["time_s"]), 3): cmd["ctrl"] for cmd in commands}
        for sample in telemetry[:: max(1, len(telemetry) // 80 or 1)]:
            touch = sample["touch"]
            wrist = sample["wrist"]
            metrics = sample["metrics"]
            obs = [
                float(sample["time_s"]),
                float(sample["active_finger_count"]),
                *[float(v) for v in sample.get("stage_qpos", [0.0] * 6)],
                *[float(v) for v in sample.get("stage_qvel", [0.0] * 6)],
                *[float(v) for v in sample.get("compliance_qpos", [0.0] * 6)],
                *[float(v) for v in sample.get("compliance_qvel", [0.0] * 6)],
                *[float(v) for v in sample.get("finger_qpos", [0.0] * 20)],
                *[float(v) for v in sample.get("finger_qvel", [0.0] * 20)],
                float(touch["thumb"]),
                float(touch["index"]),
                float(touch["middle"]),
                float(touch["ring"]),
                float(touch["little"]),
                float(sample.get("palm_touch_n", 0.0)),
                *[float(v) for v in wrist["force"]],
                *[float(v) for v in wrist["torque"]],
                *[float(v) for v in sample.get("finger_actuator_force", [0.0] * 20)],
            ]
            ctrl = command_by_time.get(round(float(sample["time_s"]) - 0.002, 3)) or (commands[-1]["ctrl"] if commands else [0.0] * 26)
            observations.append(obs)
            actions.append([float(v) for v in ctrl])
            labels.append(int(row["success"]))
            lift_labels.append(float(metrics["lift_height_m"]))
            transport_labels.append(float(metrics["transport_distance_m"]))
            drift_labels.append(float(metrics["translation_drift_m"]))
            rand = row.get("hidden_randomization", {})
            mass_metadata.append(float(rand.get("connector_mass_kg", 0.0)))
            friction_metadata.append(float(rand.get("friction_multiplier", 0.0)))
            episode_ids.append(episode_id)
            timestamps.append(float(sample["time_s"]))
            controller_ids.append({"OpenLoopGraspBaseline": 0, "AdaptiveNoTactileAblation": 1, "AdaptiveTactileGraspController": 2}[row["controller"]])
    obs_arr = np.array(observations, dtype=np.float32)
    act_arr = np.array(actions, dtype=np.float32)
    label_arr = np.array(labels, dtype=np.int8)
    lift_arr = np.array(lift_labels, dtype=np.float32)
    transport_arr = np.array(transport_labels, dtype=np.float32)
    drift_arr = np.array(drift_labels, dtype=np.float32)
    mass_arr = np.array(mass_metadata, dtype=np.float32)
    friction_arr = np.array(friction_metadata, dtype=np.float32)
    episode_arr = np.array(episode_ids, dtype=np.int32)
    time_arr = np.array(timestamps, dtype=np.float32)
    controller_arr = np.array(controller_ids, dtype=np.int8)
    out = OUTPUT_DIR / "phase2a_dataset.npz"
    np.savez_compressed(
        out,
        observations=obs_arr,
        actions=act_arr,
        evaluator_success_labels=label_arr,
        evaluator_lift_height_m=lift_arr,
        evaluator_transport_distance_m=transport_arr,
        evaluator_translation_drift_m=drift_arr,
        metadata_connector_mass_kg=mass_arr,
        metadata_friction_multiplier=friction_arr,
        episode_ids=episode_arr,
        timestamps=time_arr,
        controller_ids=controller_arr,
    )
    schema = {
        "controller_observations": [
            "time_s",
            "active_finger_count",
            "stage_qpos_0..5",
            "stage_qvel_0..5",
            "compliance_qpos_0..5",
            "compliance_qvel_0..5",
            "finger_qpos_0..19",
            "finger_qvel_0..19",
            "touch_thumb",
            "touch_index",
            "touch_middle",
            "touch_ring",
            "touch_little",
            "palm_touch",
            "wrist_fx",
            "wrist_fy",
            "wrist_fz",
            "wrist_tx",
            "wrist_ty",
            "wrist_tz",
            "finger_actuator_force_0..19",
        ],
        "actions": "26 actuator commands: six stage commands followed by 20 finger commands",
        "evaluator_labels": [
            "evaluator_success_labels",
            "evaluator_lift_height_m",
            "evaluator_transport_distance_m",
            "evaluator_translation_drift_m",
        ],
        "metadata": [
            "episode_ids",
            "timestamps",
            "controller_ids",
            "metadata_connector_mass_kg",
            "metadata_friction_multiplier",
        ],
        "forbidden_policy_fields_absent": [
            "connector_world_pose",
            "connector_quaternion",
            "randomization_values",
        ],
    }
    schema_path = OUTPUT_DIR / "phase2a_dataset_schema.json"
    schema_path.write_text(json.dumps(schema, indent=2, sort_keys=True), encoding="utf-8")
    result = {
        "dataset": "outputs/phase2a_dataset.npz",
        "schema": "outputs/phase2a_dataset_schema.json",
        "observations_shape": list(obs_arr.shape),
        "actions_shape": list(act_arr.shape),
        "size_bytes": out.stat().st_size,
        "finite": bool(np.isfinite(obs_arr).all() and np.isfinite(act_arr).all()),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def main() -> int:
    build_dataset()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

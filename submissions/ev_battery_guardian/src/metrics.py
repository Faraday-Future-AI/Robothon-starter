import csv
import json
import math
from pathlib import Path


SUCCESS_GATE_NAMES = (
    "thermal_scan_correct",
    "approach_hot_cell",
    "contact_gated_grasp",
    "force_limited_lift",
    "quarantine_placement",
    "service_latch_opened",
    "replacement_connector_inserted",
    "self_test_pressed",
)

TRAJECTORY_FIELDS = (
    "time", "state", "tip_x", "tip_y", "tip_z", "qpos_x", "qpos_y", "qpos_z",
    "grip_cmd", "finger_l_qpos", "finger_r_qpos", "hot_cell_x", "hot_cell_y",
    "hot_cell_z", "connector_x", "connector_y", "connector_z", "latch_angle", "button_depth",
)

SENSOR_FIELDS = (
    "time", "state", "touch_left_n", "touch_right_n", "grip_force_n", "button_touch_n",
    "probe_x", "probe_y", "probe_z", "over_cell_idx", "read_temp_norm", "weld_active",
)

# States in which the gripper is actually holding a payload. "Grip force" is only
# physically meaningful here; finger touch sensors can register brief single-step
# artifacts during the no-payload pusher interactions (latch/button), which are not
# grip forces and must not pollute the force-limit metric.
PAYLOAD_STATES = frozenset(
    {"CONTACT_GATED_GRASP", "FORCE_LIMITED_LIFT", "PLACE_IN_QUARANTINE", "PICK_CONNECTOR", "INSERT_CONNECTOR"}
)

# Physics runs at 500 Hz; logging every step produces multi-MB CSVs per rollout. Write
# one row per LOG_DECIMATION steps (=> 50 Hz) for compact, still-dense trajectory logs.
# Force/duration metrics are still accumulated on EVERY step (see MetricsLogger.log).
LOG_DECIMATION = 10


def _finite(value, default=0.0):
    value = float(value)
    return value if math.isfinite(value) else float(default)


def _round(value):
    return round(_finite(value), 6)


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def validate_gate_evidence(evidence, config):
    def measured(name):
        return bool(evidence.get(name, {}).get("measured", False))

    thermal = evidence.get("thermal_scan_correct", {})
    approach = evidence.get("approach_hot_cell", {})
    grasp = evidence.get("contact_gated_grasp", {})
    lift = evidence.get("force_limited_lift", {})
    quarantine = evidence.get("quarantine_placement", {})
    latch = evidence.get("service_latch_opened", {})
    connector = evidence.get("replacement_connector_inserted", {})
    button = evidence.get("self_test_pressed", {})
    return {
        "thermal_scan_correct": measured("thermal_scan_correct")
        and thermal.get("visited_count") == 6
        and thermal.get("detected_cell_idx") == thermal.get("hot_cell_idx"),
        "approach_hot_cell": measured("approach_hot_cell")
        and approach.get("xy_error_m", math.inf) < config["approach_xy_tolerance_m"]
        and approach.get("z_error_m", math.inf) < config["approach_z_tolerance_m"],
        "contact_gated_grasp": measured("contact_gated_grasp")
        and grasp.get("left_touch_n", 0.0) > config["dual_touch_threshold_n"]
        and grasp.get("right_touch_n", 0.0) > config["dual_touch_threshold_n"]
        and bool(grasp.get("weld_active", False)),
        "force_limited_lift": measured("force_limited_lift")
        and lift.get("cell_height_m", -math.inf) > config["lift_height_threshold_m"]
        and lift.get("max_grip_force_n", math.inf) <= config["force_limit_n"],
        "quarantine_placement": measured("quarantine_placement")
        and bool(quarantine.get("inside", False))
        and quarantine.get("speed_m_s", math.inf) < config["settled_speed_m_s"],
        "service_latch_opened": measured("service_latch_opened")
        and latch.get("latch_angle_rad", -math.inf) > config["latch_open_threshold_rad"],
        "replacement_connector_inserted": measured("replacement_connector_inserted")
        and connector.get("seat_xy_error_m", math.inf) < config["connector_xy_tolerance_m"]
        and connector.get("seat_z_error_m", math.inf) < config["connector_z_tolerance_m"]
        and connector.get("speed_m_s", math.inf) < config["settled_speed_m_s"],
        "self_test_pressed": measured("self_test_pressed")
        and (
            button.get("button_depth_m", 0.0) >= config["button_depth_threshold_m"]
            or button.get("button_touch_n", 0.0) > config["button_touch_threshold_n"]
        ),
    }


class MetricsLogger:
    def __init__(self, log_dir):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.trajectory_handle = (self.log_dir / "trajectory.csv").open("w", newline="", encoding="utf-8")
        self.sensor_handle = (self.log_dir / "sensor_log.csv").open("w", newline="", encoding="utf-8")
        self.trajectory_writer = csv.DictWriter(self.trajectory_handle, fieldnames=TRAJECTORY_FIELDS)
        self.sensor_writer = csv.DictWriter(self.sensor_handle, fieldnames=SENSOR_FIELDS)
        self.trajectory_writer.writeheader()
        self.sensor_writer.writeheader()
        self.max_force_n = 0.0
        self.steps = 0
        self.last_time = 0.0

    def log(self, snapshot):
        if self.steps % LOG_DECIMATION == 0:
            self.trajectory_writer.writerow({key: snapshot[key] for key in TRAJECTORY_FIELDS})
            self.sensor_writer.writerow({key: snapshot[key] for key in SENSOR_FIELDS})
        if snapshot.get("state") in PAYLOAD_STATES:
            self.max_force_n = max(self.max_force_n, _finite(snapshot["grip_force_n"]))
        self.last_time = _finite(snapshot["time"])
        self.steps += 1

    def close(self):
        if not self.trajectory_handle.closed:
            self.trajectory_handle.close()
        if not self.sensor_handle.closed:
            self.sensor_handle.close()

    def finalize(
        self,
        registration,
        seed,
        rollout_index,
        hot_cell_idx,
        detected_cell_idx,
        state_gates,
        gate_evidence,
        task_config,
        final_state,
        fail_reason,
        timestep,
    ):
        self.close()
        validated = validate_gate_evidence(gate_evidence, task_config)
        success_gates = {
            name: bool(state_gates.get(name, False) and validated[name]) for name in SUCCESS_GATE_NAMES
        }
        task_success = all(success_gates.values())
        lift = gate_evidence.get("force_limited_lift", {})
        latch = gate_evidence.get("service_latch_opened", {})
        button = gate_evidence.get("self_test_pressed", {})
        connector = gate_evidence.get("replacement_connector_inserted", {})
        report = {
            "schema_version": "1.0.0",
            "uuid": registration["uuid"],
            "project_name": registration["project_name"],
            "seed": int(seed),
            "rollout_index": int(rollout_index),
            "hot_cell_idx": int(hot_cell_idx),
            "detected_cell_idx": int(detected_cell_idx),
            "task_success": task_success,
            "success_gates": success_gates,
            "gate_evidence": gate_evidence,
            "metrics": {
                "max_force_n": _round(max(self.max_force_n, lift.get("max_grip_force_n", 0.0))),
                "latch_angle_rad": _round(latch.get("latch_angle_rad", 0.0)),
                "button_depth_m": _round(button.get("button_depth_m", 0.0)),
                "connector_seat_error_m": _round(connector.get("seat_xy_error_m", 0.0)),
                "duration_s": _round(self.last_time),
                "sim_steps": int(self.steps),
                "final_state": final_state,
                "fail_reason": fail_reason,
            },
            "physics": {"engine": "MuJoCo", "timestep_s": _round(timestep)},
            "notes": [
                "Cell and connector transport use weld assist only after simultaneous dual-touch contact.",
                "Weld relative poses are captured live; latch and button remain pure contact interactions.",
                "Every success gate is revalidated from measured evidence during finalization.",
            ],
        }
        assert report["task_success"] == all(report["success_gates"].values())
        (self.log_dir / "evaluation_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        return report


def aggregate_rollouts(reports, base_seed, force_limit_n):
    count = len(reports)
    max_forces = [_finite(report["metrics"]["max_force_n"]) for report in reports]
    durations = [_finite(report["metrics"]["duration_s"]) for report in reports]
    seat_errors = [_finite(report["metrics"]["connector_seat_error_m"]) for report in reports]
    latch_angles = [_finite(report["metrics"]["latch_angle_rad"]) for report in reports]
    button_depths = [_finite(report["metrics"]["button_depth_m"]) for report in reports]
    success_count = sum(bool(report["task_success"]) for report in reports)
    per_gate = {
        name: _round(sum(bool(report["success_gates"][name]) for report in reports) / count)
        if count
        else 0.0
        for name in SUCCESS_GATE_NAMES
    }
    return {
        "base_seed": int(base_seed),
        "num_rollouts": count,
        "seeds_used": [int(report["seed"]) for report in reports],
        "success_count": success_count,
        "success_rate": _round(success_count / count) if count else 0.0,
        "per_gate_pass_rate": per_gate,
        "force": {
            "mean_max_force_n": _round(_mean(max_forces)),
            "max_max_force_n": _round(max(max_forces, default=0.0)),
            "force_limit_n": _round(force_limit_n),
            "any_exceeded_limit": any(value > force_limit_n for value in max_forces),
        },
        "duration": {
            "mean_s": _round(_mean(durations)),
            "min_s": _round(min(durations, default=0.0)),
            "max_s": _round(max(durations, default=0.0)),
        },
        "connector_seat_error": {
            "mean_m": _round(_mean(seat_errors)),
            "max_m": _round(max(seat_errors, default=0.0)),
        },
        "latch_angle": {
            "mean_rad": _round(_mean(latch_angles)),
            "min_rad": _round(min(latch_angles, default=0.0)),
        },
        "button_depth": {
            "mean_m": _round(_mean(button_depths)),
            "min_m": _round(min(button_depths, default=0.0)),
        },
        "per_rollout": [
            {
                "rollout_index": report.get("rollout_index", index),
                "seed": report["seed"],
                "hot_cell_idx": report.get("hot_cell_idx"),
                "task_success": report["task_success"],
                "gates_passed": sum(report["success_gates"].values()),
                "max_force_n": report["metrics"]["max_force_n"],
                "duration_s": report["metrics"]["duration_s"],
                "fail_reason": report["metrics"].get("fail_reason", ""),
            }
            for index, report in enumerate(reports)
        ],
        "notes": "Deterministic seeds; rates are computed from physically revalidated gate evidence.",
    }


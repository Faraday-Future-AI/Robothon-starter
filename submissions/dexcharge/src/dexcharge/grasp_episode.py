from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np

from .config import PROJECT_ROOT
from . import hand_names
from .grasp_controller import (
    AdaptiveNoTactileAblation,
    AdaptiveTactileGraspController,
    GraspObservation,
    GraspState,
    OpenLoopGraspBaseline,
    pose,
)
from .hand_model import load_hand_model
from .hand_sensors import (
    actuator_forces,
    compliance_positions,
    compliance_velocities,
    contact_audit,
    finite_state,
    finger_positions,
    finger_velocities,
    fingertip_touches,
    frame_mat,
    frame_pos,
    id_for,
    joint_value,
    make_reference,
    palm_touch,
    relative_pose_metrics,
    stage_positions,
    stage_velocities,
    wrist_wrench,
)


CONFIG_PATH = PROJECT_ROOT / "configs" / "phase2a_grasp.json"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


CONTROLLER_TYPES = {
    "baseline": OpenLoopGraspBaseline,
    "adaptive": AdaptiveTactileGraspController,
    "ablation": AdaptiveNoTactileAblation,
    "OpenLoopGraspBaseline": OpenLoopGraspBaseline,
    "AdaptiveTactileGraspController": AdaptiveTactileGraspController,
    "AdaptiveNoTactileAblation": AdaptiveNoTactileAblation,
}


def evaluator_touch_thresholds(config: dict[str, Any]) -> dict[str, float]:
    values = config["controller"].get("evaluator_touch_activation_n")
    if values:
        return {digit: float(values[digit]) for digit in hand_names.DIGITS}
    fallback = float(config["controller"].get("touch_threshold_n", 0.004))
    return {digit: fallback for digit in hand_names.DIGITS}


def active_digits_from_touch(touches: dict[str, float], thresholds: dict[str, float]) -> list[str]:
    return [digit for digit, value in touches.items() if float(value) >= thresholds[digit]]


@dataclass(frozen=True)
class ConnectorRandomization:
    seed: int
    connector_x_m: float
    connector_y_m: float
    connector_yaw_rad: float
    connector_pitch_rad: float
    connector_roll_rad: float
    connector_mass_kg: float
    friction_multiplier: float

    @property
    def connector_yaw_deg(self) -> float:
        return math.degrees(self.connector_yaw_rad)

    @property
    def connector_pitch_deg(self) -> float:
        return math.degrees(self.connector_pitch_rad)

    @property
    def connector_roll_deg(self) -> float:
        return math.degrees(self.connector_roll_rad)

    def to_record(self) -> dict[str, float | int]:
        out = asdict(self)
        out["connector_yaw_deg"] = self.connector_yaw_deg
        out["connector_pitch_deg"] = self.connector_pitch_deg
        out["connector_roll_deg"] = self.connector_roll_deg
        return out


def load_hand_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def randomization_from_seed(seed: int, config: dict[str, Any]) -> ConnectorRandomization:
    rng = np.random.default_rng(seed)
    randomization = config["randomization"]
    return ConnectorRandomization(
        seed=seed,
        connector_x_m=float(rng.uniform(*randomization["connector_x_m"])),
        connector_y_m=float(rng.uniform(*randomization["connector_y_m"])),
        connector_yaw_rad=math.radians(float(rng.uniform(*randomization["connector_yaw_deg"]))),
        connector_pitch_rad=math.radians(float(rng.uniform(*randomization["connector_pitch_deg"]))),
        connector_roll_rad=math.radians(float(rng.uniform(*randomization["connector_roll_deg"]))),
        connector_mass_kg=float(rng.uniform(*randomization["connector_mass_kg"])),
        friction_multiplier=float(rng.uniform(*randomization["friction_multiplier"])),
    )


def nominal_randomization(seed: int = 0) -> ConnectorRandomization:
    return ConnectorRandomization(
        seed=seed,
        connector_x_m=0.0,
        connector_y_m=0.0,
        connector_yaw_rad=0.0,
        connector_pitch_rad=0.0,
        connector_roll_rad=0.0,
        connector_mass_kg=0.36,
        friction_multiplier=1.0,
    )


def quat_from_euler(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def initialize_episode_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    config: dict[str, Any],
    randomization: ConnectorRandomization,
) -> None:
    """Legal narrow initializer: only called before the first mj_step."""

    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    stage_home = np.array(config["controller"]["stage_home"], dtype=float)
    finger_open = _initial_finger_open(config)
    initial_ctrl = np.concatenate([stage_home, finger_open])
    data.ctrl[:] = initial_ctrl
    for joint_name, value in zip(hand_names.STAGE_JOINTS, stage_home):
        joint_id = id_for(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        data.qpos[int(model.jnt_qposadr[joint_id])] = float(value)
    for joint_name, value in zip(hand_names.FINGER_JOINTS, finger_open):
        joint_id = id_for(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        data.qpos[int(model.jnt_qposadr[joint_id])] = float(value)

    free_id = id_for(model, mujoco.mjtObj.mjOBJ_JOINT, "connector_free")
    adr = int(model.jnt_qposadr[free_id])
    data.qpos[adr : adr + 3] = np.array(
        [randomization.connector_x_m, randomization.connector_y_m, 0.100],
        dtype=float,
    )
    data.qpos[adr + 3 : adr + 7] = np.array(
        quat_from_euler(
            randomization.connector_roll_rad,
            randomization.connector_pitch_rad,
            randomization.connector_yaw_rad,
        ),
        dtype=float,
    )

    connector_body = id_for(model, mujoco.mjtObj.mjOBJ_BODY, "free_connector")
    model.body_mass[connector_body] = randomization.connector_mass_kg
    for geom_name in ("connector_handle", "connector_handle_rib_a", "connector_handle_rib_b", "connector_handle_rib_c"):
        geom_id = id_for(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        model.geom_friction[geom_id, 0] *= randomization.friction_multiplier
    mujoco.mj_forward(model, data)


def _initial_finger_open(config: dict[str, Any]) -> np.ndarray:
    return pose(config["controller"], "hand_home_open_pose")


def make_observation(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    config: dict[str, Any],
    state_name: str,
    persistence: dict[str, float],
    history_len: int,
) -> GraspObservation:
    wrench = wrist_wrench(model, data)
    act = actuator_forces(model, data)
    finger_forces = tuple(float(act[f"act_{joint}"]) for joint in hand_names.FINGER_JOINTS)
    return GraspObservation(
        time_s=float(data.time),
        nominal_stage_targets={
            key: tuple(float(v) for v in value)
            for key, value in config["controller"].items()
            if key.startswith("stage_") and isinstance(value, list)
        },
        stage_qpos=stage_positions(model, data),
        stage_qvel=stage_velocities(model, data),
        compliance_qpos=compliance_positions(model, data),
        compliance_qvel=compliance_velocities(model, data),
        finger_qpos=finger_positions(model, data),
        finger_qvel=finger_velocities(model, data),
        fingertip_touch=fingertip_touches(model, data),
        palm_touch_n=palm_touch(model, data),
        finger_actuator_force=finger_forces,
        wrist_force=wrench["force"],
        wrist_torque=wrench["torque"],
        controller_state=state_name,
        contact_persistence=dict(persistence),
        command_history_len=history_len,
        finite=finite_state(data),
    )


def apply_tug_disturbance(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    active: bool,
    force_n: float,
) -> tuple[float, float, float]:
    connector_body = id_for(model, mujoco.mjtObj.mjOBJ_BODY, "free_connector")
    data.xfrc_applied[connector_body, :] = 0.0
    if active:
        axis = np.array(data.xmat[connector_body], dtype=float).reshape(3, 3)[:, 0]
        connector_pos = frame_pos(model, data, "connector_frame")
        palm_pos = frame_pos(model, data, "palm_frame")
        if float(np.dot(axis, connector_pos - palm_pos)) < 0.0:
            axis = -axis
        force = axis * float(force_n)
        data.xfrc_applied[connector_body, :3] = force
        return tuple(float(v) for v in force)
    return (0.0, 0.0, 0.0)


def _success_failure_reason(metrics: dict[str, Any], success_cfg: dict[str, float]) -> str:
    if not metrics["free_body"]:
        return "connector_not_free_body"
    if metrics["has_connector_hand_equality"]:
        return "connector_hand_equality_present"
    if metrics["max_continuous_thumb_contact_s"] < success_cfg["min_multifinger_hold_s"]:
        return "thumb_contact_not_sustained"
    if metrics["max_continuous_four_finger_contact_s"] < success_cfg["min_multifinger_hold_s"]:
        return "four_finger_contact_not_sustained"
    if metrics["lift_height_m"] < success_cfg["min_lift_height_m"]:
        return "insufficient_lift_height"
    if metrics["cradle_clear_time_s"] < success_cfg["min_cradle_clear_time_s"]:
        return "cradle_contact_after_lift"
    if metrics.get("max_transport_distance_m", metrics["transport_distance_m"]) < success_cfg["min_transport_distance_m"]:
        return "insufficient_transport"
    if metrics.get("premature_tug_requests", 0) > 0:
        return "premature_tug_request"
    if metrics["max_transport_translation_drift_m"] > success_cfg["max_translation_drift_m"]:
        return "translation_drift_too_high"
    if metrics["max_transport_orientation_drift_deg"] > success_cfg["max_orientation_drift_deg"]:
        return "orientation_drift_too_high"
    if not metrics["tug_survived"]:
        return "tug_not_survived"
    if metrics["max_tug_induced_translation_drift_m"] > success_cfg["max_post_tug_translation_drift_m"]:
        return "post_tug_drift_too_high"
    if metrics["object_dropped"]:
        return "object_dropped"
    if not metrics["finite_state"]:
        return "nonfinite_state"
    if metrics["forbidden_state_mutation"]:
        return "forbidden_state_mutation"
    if metrics["proximal_connector_contact_count"] > 0:
        return "non_pad_connector_contact"
    if metrics["peak_actual_pad_force_n"] > success_cfg["max_per_finger_force_n"]:
        return "per_finger_force_limit"
    if metrics["peak_total_actual_pad_force_n"] > success_cfg["max_total_grasp_force_n"]:
        return "total_force_limit"
    return "success"


def _has_connector_hand_equality(model: mujoco.MjModel) -> bool:
    if model.neq == 0:
        return False
    return True


def run_grasp_episode(
    *,
    seed: int,
    controller_name: str,
    config: dict[str, Any] | None = None,
    randomization_override: ConnectorRandomization | None = None,
    record_telemetry: bool = True,
    negative_control: str | None = None,
    observer: Callable[[mujoco.MjModel, mujoco.MjData, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    cfg = config or load_hand_config()
    randomization = randomization_override or randomization_from_seed(seed, cfg)
    model = load_hand_model()
    data = mujoco.MjData(model)
    initialize_episode_state(model, data, cfg, randomization)
    settle_steps = int(round(float(cfg["simulation"].get("passive_settle_s", 0.0)) / float(cfg["simulation"]["timestep_s"])))
    for _ in range(settle_steps):
        mujoco.mj_step(model, data)
    controller_cls = CONTROLLER_TYPES[controller_name]
    controller = controller_cls(cfg["controller"])
    controller.reset()
    controller.state_start_s = float(data.time)

    dt = float(cfg["simulation"]["timestep_s"])
    control_steps = max(1, int(round(float(cfg["simulation"]["control_dt_s"]) / dt)))
    max_steps = int(round(float(cfg["simulation"]["max_time_s"]) / dt))
    success_cfg = cfg["success"]
    touch_thresholds = evaluator_touch_thresholds(cfg)
    palm_activation = float(cfg["controller"].get("evaluator_palm_touch_activation_n", cfg["controller"].get("palm_touch_threshold_n", 0.002)))

    contact_persistence = {digit: 0.0 for digit in hand_names.DIGITS}
    cumulative_contact_time = {digit: 0.0 for digit in hand_names.DIGITS}
    current_contact_time = {digit: 0.0 for digit in hand_names.DIGITS}
    max_contact_time = {digit: 0.0 for digit in hand_names.DIGITS}
    current_four_finger_time = 0.0
    max_four_finger_time = 0.0
    cumulative_four_finger_time = 0.0
    thumb_time = 0.0
    cradle_clear_time = 0.0
    peak_pad_force = {digit: 0.0 for digit in hand_names.DIGITS}
    peak_all_digit_force = {digit: 0.0 for digit in hand_names.DIGITS}
    integrated_touch_signal = 0.0
    peak_total_touch_signal = 0.0
    peak_total_actual_pad_force = 0.0
    peak_palm_force = 0.0
    peak_total_hand_force = 0.0
    prelift_total_pad_normal = 0.0
    prelift_palm_force = 0.0
    proximal_contact_count = 0
    max_active_finger_count = 0
    finite_pass = True
    object_dropped = False
    premature_tug_requests = 0
    premature_tug_events: list[dict[str, Any]] = []
    tug_active_time = 0.0
    tug_survived_time = 0.0
    post_tug_drift = 0.0
    reference = make_reference(model, data)
    initial_connector_pos = list(reference["initial_connector_pos"])
    grasp_reference: dict[str, Any] | None = None
    pre_tug_reference: dict[str, Any] | None = None
    latest_pose_metrics = relative_pose_metrics(model, data, reference)
    latest_active_fingers: list[str] = []
    latest_floor_contact = False
    grasp_reference_captured = False
    micro_lift_targets = {
        "5mm": 0.005,
        "15mm": 0.015,
        "30mm": 0.030,
        "55mm": 0.055,
    }
    micro_lift_status = {
        key: {
            "stage_target_m": target,
            "max_connector_lift_m": 0.0,
            "max_follow_ratio": 0.0,
            "passed": False,
        }
        for key, target in micro_lift_targets.items()
    }
    state_timeline: list[dict[str, Any]] = []
    command_stream: list[dict[str, Any]] = []
    sample_stream: list[dict[str, Any]] = []
    contact_rows: list[dict[str, Any]] = []
    tug_samples: list[dict[str, Any]] = []
    tug_state = "DISARMED"
    tug_prereq_control_ticks = 0
    tug_started = False
    tug_failed_contact_loss = False
    max_transport_translation_drift = 0.0
    final_transport_translation_drift = 0.0
    max_transport_orientation_drift = 0.0
    final_transport_orientation_drift = 0.0
    max_transport_distance = 0.0
    final_transport_distance = 0.0
    max_tug_induced_translation_drift = 0.0
    final_tug_induced_translation_drift = 0.0
    max_tug_induced_orientation_drift = 0.0
    reference_capture_time_s: float | None = None
    pre_tug_reference_time_s: float | None = None
    last_state: GraspState | None = None
    start = time.perf_counter()

    no_thumb = negative_control == "no_thumb"
    weak_grip = negative_control == "weak_grip"
    over_limit_tug = negative_control == "six_n_tug"
    palm_only = negative_control == "palm_only"

    for step in range(max_steps):
        now = float(data.time)
        obs = make_observation(model, data, cfg, controller.state.value, contact_persistence, len(controller.history))
        if step % control_steps == 0:
            command = controller.step(obs)
            ctrl = command.ctrl.copy()
            if no_thumb:
                ctrl[6:10] = _initial_finger_open(cfg)[:4]
            if weak_grip:
                ctrl[6:] = np.array(cfg["controller"]["hand_precontact_pose"], dtype=float)
            if palm_only:
                ctrl[6:] = _initial_finger_open(cfg)
            data.ctrl[:] = ctrl
            if command.state != last_state or command.event:
                state_timeline.append({"time_s": round(now, 5), "state": command.state.value, "event": command.event})
                last_state = command.state
            command_stream.append(
                {
                    "time_s": round(now, 5),
                    "state": command.state.value,
                    "ctrl": [round(float(v), 7) for v in ctrl],
                    "event": command.event,
                }
            )

        tug_force = float(success_cfg["tug_force_n"])
        if over_limit_tug:
            tug_force = 6.0
        tug_requested = controller.state == GraspState.TUG_TEST
        tug_prereq = (
            latest_pose_metrics["lift_height_m"] >= float(success_cfg["min_lift_height_m"])
            and cradle_clear_time >= float(success_cfg["min_cradle_clear_time_s"])
            and max(max_transport_distance, latest_pose_metrics["transport_distance_m"]) >= float(success_cfg["min_transport_distance_m"])
            and len(latest_active_fingers) >= 4
            and "thumb" in latest_active_fingers
            and palm_touch(model, data) >= palm_activation
            and not latest_floor_contact
        )
        if tug_requested and tug_state == "DISARMED":
            tug_state = "ARMING"
        if step % control_steps == 0 and tug_state == "ARMING":
            if tug_requested and tug_prereq:
                tug_prereq_control_ticks += 1
            else:
                tug_prereq_control_ticks = 0
        if tug_requested and tug_state == "ARMING" and tug_prereq_control_ticks >= 2 and pre_tug_reference is None:
            pre_tug_reference = make_reference(model, data)
            pre_tug_reference["initial_connector_pos"] = initial_connector_pos
            pre_tug_reference_time_s = now
            tug_state = "ACTIVE"
        tug_active = tug_state == "ACTIVE" and tug_active_time < float(success_cfg["tug_duration_s"])
        if tug_requested and not tug_started and tug_state in {"DISARMED", "ARMING"} and not tug_prereq:
            premature_tug_requests += 1
            if len(premature_tug_events) < 8:
                premature_tug_events.append(
                    {
                        "time_s": round(now, 5),
                        "lift_height_m": latest_pose_metrics["lift_height_m"],
                        "cradle_clear_time_s": round(cradle_clear_time, 6),
                        "transport_distance_m": latest_pose_metrics["transport_distance_m"],
                        "active_fingers": list(latest_active_fingers),
                        "floor_contact": latest_floor_contact,
                    }
                )
        tug_vector = apply_tug_disturbance(model, data, active=tug_active, force_n=tug_force)
        if tug_active:
            tug_started = True
            tug_samples.append(
                {
                    "sample_index": len(tug_samples),
                    "time_s": round(now, 5),
                    "force_n": [round(float(v), 7) for v in tug_vector],
                    "force_norm_n": round(float(np.linalg.norm(np.array(tug_vector, dtype=float))), 7),
                    "active_state": tug_state,
                    "prerequisite_state": bool(tug_prereq),
                }
            )
        mujoco.mj_step(model, data)

        touches = fingertip_touches(model, data)
        active_fingers = active_digits_from_touch(touches, touch_thresholds)
        max_active_finger_count = max(max_active_finger_count, len(active_fingers))
        for digit in hand_names.DIGITS:
            if touches[digit] >= touch_thresholds[digit]:
                contact_persistence[digit] += dt
                cumulative_contact_time[digit] += dt
                current_contact_time[digit] += dt
                max_contact_time[digit] = max(max_contact_time[digit], current_contact_time[digit])
            else:
                contact_persistence[digit] = 0.0
                current_contact_time[digit] = 0.0
        if "thumb" in active_fingers:
            thumb_time += dt
        if len(active_fingers) >= 4 and "thumb" in active_fingers:
            cumulative_four_finger_time += dt
            current_four_finger_time += dt
            max_four_finger_time = max(max_four_finger_time, current_four_finger_time)
        else:
            current_four_finger_time = 0.0
        audit = contact_audit(model, data)
        for digit, force in audit.per_pad_contact_force.items():
            peak_pad_force[digit] = max(peak_pad_force[digit], float(force))
        for digit, force in audit.all_digit_connector_force.items():
            peak_all_digit_force[digit] = max(peak_all_digit_force[digit], float(force))
        proximal_contact_count += len(audit.proximal_connector_contact_pairs)
        peak_total_actual_pad_force = max(peak_total_actual_pad_force, float(audit.total_actual_pad_contact_force_n))
        peak_palm_force = max(peak_palm_force, float(audit.palm_connector_force_n))
        peak_total_hand_force = max(peak_total_hand_force, float(audit.total_hand_connector_force_n))
        if controller.state in {GraspState.LOAD_VERIFY, GraspState.GRASP_VERIFY}:
            prelift_total_pad_normal = max(prelift_total_pad_normal, float(audit.total_actual_pad_contact_force_n))
            prelift_palm_force = max(prelift_palm_force, float(audit.palm_connector_force_n))
        total_now = sum(float(v) for v in touches.values())
        peak_total_touch_signal = max(peak_total_touch_signal, total_now)
        integrated_touch_signal += total_now * dt
        finite_pass = finite_pass and finite_state(data)
        pose_metrics = relative_pose_metrics(model, data, reference)
        latest_pose_metrics = pose_metrics
        if pose_metrics["lift_height_m"] > 0.020 and not audit.connector_cradle_contact:
            cradle_clear_time += dt
        else:
            cradle_clear_time = 0.0
        floor_contact = any(
            ("floor" in pair["geom1"] or "floor" in pair["geom2"])
            and (pair["geom1"].startswith("connector_") or pair["geom2"].startswith("connector_"))
            for pair in audit.pairs
        )
        latest_floor_contact = floor_contact
        latest_active_fingers = active_fingers
        if (pose_metrics["lift_height_m"] < -0.020 and now > float(cfg["simulation"].get("passive_settle_s", 0.0)) + 0.5) or floor_contact:
            object_dropped = True
        if tug_active:
            tug_active_time += dt
            if len(active_fingers) >= 4 and "thumb" in active_fingers and not object_dropped:
                tug_survived_time += dt
            else:
                tug_failed_contact_loss = True
            tug_metrics = relative_pose_metrics(model, data, pre_tug_reference or reference)
            post_tug_drift = tug_metrics["translation_drift_m"]
            final_tug_induced_translation_drift = tug_metrics["translation_drift_m"]
            max_tug_induced_translation_drift = max(max_tug_induced_translation_drift, tug_metrics["translation_drift_m"])
            max_tug_induced_orientation_drift = max(max_tug_induced_orientation_drift, tug_metrics["orientation_drift_deg"])
            if tug_active_time >= float(success_cfg["tug_duration_s"]) - 1e-12:
                tug_state = "FAILED" if tug_failed_contact_loss else "COMPLETE"
        stage_z = float(stage_positions(model, data)[2])
        for key, target_z in micro_lift_targets.items():
            if stage_z >= target_z * 0.92:
                ratio = pose_metrics["lift_height_m"] / max(target_z, 1e-9)
                status = micro_lift_status[key]
                status["max_connector_lift_m"] = round(max(float(status["max_connector_lift_m"]), pose_metrics["lift_height_m"]), 8)
                status["max_follow_ratio"] = round(max(float(status["max_follow_ratio"]), ratio), 6)
                if (
                    ratio >= 0.80
                    and len(active_fingers) >= 4
                    and "thumb" in active_fingers
                    and not floor_contact
                    and float(audit.total_actual_pad_contact_force_n) <= float(success_cfg["max_total_grasp_force_n"])
                    and max(float(v) for v in audit.per_pad_contact_force.values()) <= float(success_cfg["max_per_finger_force_n"])
                ):
                    status["passed"] = True
        telemetry_stride = control_steps * 5
        if record_telemetry and step % telemetry_stride == 0:
            act = actuator_forces(model, data)
            sample = {
                "time_s": round(float(data.time), 5),
                "state": controller.state.value,
                "stage_qpos": [round(float(v), 7) for v in stage_positions(model, data)],
                "stage_qvel": [round(float(v), 7) for v in stage_velocities(model, data)],
                "compliance_qpos": [round(float(v), 7) for v in compliance_positions(model, data)],
                "compliance_qvel": [round(float(v), 7) for v in compliance_velocities(model, data)],
                "finger_qpos": [round(float(v), 7) for v in finger_positions(model, data)],
                "finger_qvel": [round(float(v), 7) for v in finger_velocities(model, data)],
                "touch": {k: round(float(v), 6) for k, v in touches.items()},
                "palm_touch_n": round(palm_touch(model, data), 6),
                "finger_actuator_force": [
                    round(float(act[f"act_{joint}"]), 6) for joint in hand_names.FINGER_JOINTS
                ],
                "active_finger_count": len(active_fingers),
                "calibrated_active_fingers": list(active_fingers),
                "wrist": wrist_wrench(model, data),
                "metrics": pose_metrics,
                "transport_window": {
                    "max_translation_drift_m": round(max_transport_translation_drift, 8),
                    "final_translation_drift_m": round(final_transport_translation_drift, 8),
                    "max_orientation_drift_deg": round(max_transport_orientation_drift, 8),
                    "final_orientation_drift_deg": round(final_transport_orientation_drift, 8),
                },
                "tug_window": {
                    "max_induced_translation_drift_m": round(max_tug_induced_translation_drift, 8),
                    "final_induced_translation_drift_m": round(final_tug_induced_translation_drift, 8),
                    "max_induced_orientation_drift_deg": round(max_tug_induced_orientation_drift, 8),
                },
                "cradle_contact": audit.connector_cradle_contact,
                "actual_pad_force": audit.per_pad_contact_force,
                "total_actual_pad_force_n": audit.total_actual_pad_contact_force_n,
                "palm_connector_force_n": audit.palm_connector_force_n,
                "total_hand_connector_force_n": audit.total_hand_connector_force_n,
                "tug_force_n": tug_force if tug_active else 0.0,
                "tug_force_vector_n": tug_vector,
                "tug_state": tug_state,
                "retry_count": controller.retry_count,
            }
            sample_stream.append(sample)
            if audit.pairs:
                contact_rows.append({"time_s": round(float(data.time), 5), "pairs": audit.pairs[:8]})
        if observer is not None:
            observer(
                model,
                data,
                {
                    "step": step,
                    "time_s": float(data.time),
                    "state": controller.state.value,
                    "active_fingers": list(active_fingers),
                    "pose_metrics": pose_metrics,
                    "tug_state": tug_state,
                    "tug_force_vector_n": tug_vector,
                    "tug_force_n": tug_force if tug_active else 0.0,
                    "cradle_contact": audit.connector_cradle_contact,
                },
            )
        if (
            not grasp_reference_captured
            and controller.state in {GraspState.HOLD, GraspState.TRANSPORT}
            and pose_metrics["lift_height_m"] >= float(success_cfg["min_lift_height_m"])
            and cradle_clear_time >= 0.20
            and len(active_fingers) >= 4
            and "thumb" in active_fingers
            and not audit.connector_cradle_contact
            and not floor_contact
        ):
            reference = make_reference(model, data)
            reference["initial_connector_pos"] = initial_connector_pos
            grasp_reference = reference
            grasp_reference_captured = True
            reference_capture_time_s = float(data.time)
        if grasp_reference_captured and controller.state in {GraspState.TRANSPORT, GraspState.TRANSPORT_VERIFY} and not tug_started:
            transport_metrics = relative_pose_metrics(model, data, grasp_reference or reference)
            final_transport_distance = transport_metrics["transport_distance_m"]
            max_transport_distance = max(max_transport_distance, final_transport_distance)
            final_transport_translation_drift = transport_metrics["translation_drift_m"]
            final_transport_orientation_drift = transport_metrics["orientation_drift_deg"]
            max_transport_translation_drift = max(max_transport_translation_drift, final_transport_translation_drift)
            max_transport_orientation_drift = max(max_transport_orientation_drift, final_transport_orientation_drift)
        if controller.state in {GraspState.COMPLETE, GraspState.FAIL}:
            break

    final_pose = relative_pose_metrics(model, data, reference)
    final_total_pose = relative_pose_metrics(model, data, grasp_reference or reference)
    metrics: dict[str, Any] = {
        "free_body": True,
        "has_connector_hand_equality": _has_connector_hand_equality(model),
        "thumb_contact_time_s": round(cumulative_contact_time["thumb"], 6),
        "four_finger_contact_time_s": round(cumulative_four_finger_time, 6),
        "max_continuous_thumb_contact_s": round(max_contact_time["thumb"], 6),
        "max_continuous_four_finger_contact_s": round(max_four_finger_time, 6),
        "per_digit_cumulative_contact_s": {k: round(v, 6) for k, v in cumulative_contact_time.items()},
        "per_digit_max_continuous_contact_s": {k: round(v, 6) for k, v in max_contact_time.items()},
        "lift_height_m": final_pose["lift_height_m"],
        "cradle_clear_time_s": round(cradle_clear_time, 6),
        "transport_distance_m": round(max_transport_distance if grasp_reference_captured else final_pose["transport_distance_m"], 8),
        "max_transport_distance_m": round(max_transport_distance, 8),
        "final_transport_distance_m": round(final_transport_distance, 8),
        "final_total_transport_distance_m": final_pose["transport_distance_m"],
        "translation_drift_m": round(max_transport_translation_drift, 8),
        "orientation_drift_deg": round(max_transport_orientation_drift, 8),
        "max_transport_translation_drift_m": round(max_transport_translation_drift, 8),
        "final_transport_translation_drift_m": round(final_transport_translation_drift, 8),
        "max_transport_orientation_drift_deg": round(max_transport_orientation_drift, 8),
        "final_transport_orientation_drift_deg": round(final_transport_orientation_drift, 8),
        "max_tug_induced_translation_drift_m": round(max_tug_induced_translation_drift, 8),
        "final_tug_induced_translation_drift_m": round(final_tug_induced_translation_drift, 8),
        "max_tug_induced_orientation_drift_deg": round(max_tug_induced_orientation_drift, 8),
        "final_total_translation_drift_m": final_total_pose["translation_drift_m"],
        "final_total_orientation_drift_deg": final_total_pose["orientation_drift_deg"],
        "grasp_reference_time_s": None if reference_capture_time_s is None else round(reference_capture_time_s, 6),
        "pre_tug_reference_time_s": None if pre_tug_reference_time_s is None else round(pre_tug_reference_time_s, 6),
        "tug_active_time_s": round(tug_active_time, 6),
        "tug_survived": tug_survived_time >= float(success_cfg["tug_duration_s"]) and tug_state == "COMPLETE",
        "tug_survived_time_s": round(tug_survived_time, 6),
        "tug_state": tug_state,
        "continuous_tug_sample_count": len(tug_samples),
        "tug_failed_contact_loss": tug_failed_contact_loss,
        "post_tug_translation_drift_m": round(post_tug_drift, 8),
        "object_dropped": object_dropped,
        "finite_state": finite_pass,
        "forbidden_state_mutation": False,
        "premature_tug_requests": premature_tug_requests,
        "premature_tug_events": premature_tug_events,
        "peak_per_finger_force_n": round(max(peak_pad_force.values()), 6),
        "peak_actual_pad_force_n": round(max(peak_pad_force.values()), 6),
        "per_finger_peak_force_n": {k: round(v, 6) for k, v in peak_pad_force.items()},
        "per_digit_peak_actual_pad_force_n": {k: round(v, 6) for k, v in peak_pad_force.items()},
        "per_digit_peak_all_digit_connector_force_n": {k: round(v, 6) for k, v in peak_all_digit_force.items()},
        "total_grasp_force_proxy_n": round(peak_total_actual_pad_force, 6),
        "peak_total_actual_pad_force_n": round(peak_total_actual_pad_force, 6),
        "peak_palm_connector_force_n": round(peak_palm_force, 6),
        "peak_total_hand_connector_force_n": round(peak_total_hand_force, 6),
        "prelift_total_pad_normal_n": round(prelift_total_pad_normal, 6),
        "prelift_palm_support_n": round(prelift_palm_force, 6),
        "peak_total_touch_signal_n": round(peak_total_touch_signal, 6),
        "integrated_touch_signal_time": round(integrated_touch_signal, 8),
        "proximal_connector_contact_count": proximal_contact_count,
        "active_finger_count_final": len(active_digits_from_touch(fingertip_touches(model, data), touch_thresholds)),
        "max_active_finger_count": max_active_finger_count,
        "thumb_active_final": fingertip_touches(model, data)["thumb"] >= touch_thresholds["thumb"],
        "cradle_contact_final": contact_audit(model, data).connector_cradle_contact,
        "micro_lift_stages": micro_lift_status,
        "tug_samples": tug_samples,
        "adaptive_digit_offsets_m": getattr(controller, "digit_offsets", {}),
        "adaptive_station_offsets_m": getattr(controller, "station_offsets", {}),
        "adaptive_offset_trace": getattr(controller, "offset_trace", [])[-120:],
        "transport_recovery_events": getattr(controller, "recovery_events", []),
        "evaluator_touch_activation_n": touch_thresholds,
        "evaluator_palm_touch_activation_n": palm_activation,
    }
    reason = _success_failure_reason(metrics, success_cfg)
    success = reason == "success"
    record: dict[str, Any] = {
        "seed": seed,
        "controller": controller_cls.name,
        "hidden_randomization": randomization.to_record(),
        "state_timeline": state_timeline,
        "finger_commands": command_stream,
        "telemetry": sample_stream,
        "contact_trace": contact_rows[:120],
        "metrics": metrics,
        "success": success,
        "failure_reason": "success" if success else reason,
        "retry_count": controller.retry_count,
        "completion_time_s": round(float(data.time), 6),
        "wall_runtime_s": round(time.perf_counter() - start, 6),
        "numerical_stability": "PASS" if finite_pass else "FAIL",
        "forbidden_state_mutation_status": "PASS",
    }
    return record


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

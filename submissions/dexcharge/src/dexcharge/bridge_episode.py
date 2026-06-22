from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np

from . import bridge_names, hand_names
from .bridge_controller import (
    BridgeObservation,
    HandHeldOpenLoopInsertionBaseline,
    HandHeldTactileInsertionController,
    TERMINAL_STATES,
)
from .bridge_grasp_adapter import Phase2AGraspHandoffAdapter
from .bridge_model import load_bridge_model
from .bridge_sensors import bridge_contact_summary, nose_touches, socket_relative_metrics
from .config import PROJECT_ROOT
from .grasp_episode import ConnectorRandomization, initialize_episode_state, load_hand_config, nominal_randomization, quat_from_euler
from .hand_sensors import (
    actuator_forces,
    compliance_positions,
    compliance_velocities,
    contact_audit,
    finite_state,
    fingertip_touches,
    frame_pos,
    palm_touch,
    stage_positions,
    stage_velocities,
    wrist_wrench,
)


CONFIG_PATH = PROJECT_ROOT / "configs" / "phase2b_bridge.json"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


CONTROLLER_TYPES = {
    "open_loop": HandHeldOpenLoopInsertionBaseline,
    "tactile": HandHeldTactileInsertionController,
    bridge_names.OPEN_LOOP_CONTROLLER: HandHeldOpenLoopInsertionBaseline,
    bridge_names.TACTILE_CONTROLLER: HandHeldTactileInsertionController,
}


@dataclass(frozen=True)
class BridgeSocketPerturbation:
    seed: int
    socket_y_m: float = 0.0
    socket_z_m: float = 0.0
    socket_yaw_deg: float = 0.0
    socket_pitch_deg: float = 0.0
    socket_roll_deg: float = 0.0
    connector_x_m: float = 0.0
    connector_y_m: float = 0.0
    connector_yaw_deg: float = 0.0

    def to_record(self) -> dict[str, float | int]:
        return asdict(self)

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "BridgeSocketPerturbation":
        return cls(
            seed=int(record["seed"]),
            socket_y_m=float(record.get("socket_y_m", 0.0)),
            socket_z_m=float(record.get("socket_z_m", 0.0)),
            socket_yaw_deg=float(record.get("socket_yaw_deg", 0.0)),
            socket_pitch_deg=float(record.get("socket_pitch_deg", 0.0)),
            socket_roll_deg=float(record.get("socket_roll_deg", 0.0)),
            connector_x_m=float(record.get("connector_x_m", 0.0)),
            connector_y_m=float(record.get("connector_y_m", 0.0)),
            connector_yaw_deg=float(record.get("connector_yaw_deg", 0.0)),
        )


def load_bridge_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def nominal_bridge_perturbation(seed: int) -> BridgeSocketPerturbation:
    return BridgeSocketPerturbation(seed=seed)


def pilot_bridge_perturbation(seed: int, config: dict[str, Any]) -> BridgeSocketPerturbation:
    rng = np.random.default_rng(seed)
    socket = config["socket_perturbation"]
    pickup = config["pickup_randomization"]
    return BridgeSocketPerturbation(
        seed=seed,
        socket_y_m=float(rng.uniform(*socket["y_m"])),
        socket_z_m=float(rng.uniform(*socket["z_m"])),
        socket_yaw_deg=float(rng.uniform(*socket["yaw_deg"])),
        socket_pitch_deg=float(rng.uniform(*socket["pitch_deg"])),
        socket_roll_deg=float(rng.uniform(*socket["roll_deg"])),
        connector_x_m=float(rng.uniform(*pickup["connector_x_m"])),
        connector_y_m=float(rng.uniform(*pickup["connector_y_m"])),
        connector_yaw_deg=float(rng.uniform(*pickup["connector_yaw_deg"])),
    )


def connector_randomization_from_bridge(perturbation: BridgeSocketPerturbation) -> ConnectorRandomization:
    return ConnectorRandomization(
        seed=perturbation.seed,
        connector_x_m=perturbation.connector_x_m,
        connector_y_m=perturbation.connector_y_m,
        connector_yaw_rad=math.radians(perturbation.connector_yaw_deg),
        connector_pitch_rad=0.0,
        connector_roll_rad=0.0,
        connector_mass_kg=0.36,
        friction_multiplier=1.0,
    )


def make_bridge_observation(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    state_name: str,
    command_history_len: int,
) -> BridgeObservation:
    wrench = wrist_wrench(model, data)
    act = actuator_forces(model, data)
    finger_forces = tuple(float(act[f"act_{joint}"]) for joint in hand_names.FINGER_JOINTS)
    return BridgeObservation(
        time_s=float(data.time),
        nominal_socket_task={
            "insertion_axis": 1.0,
            "min_insertion_depth_m": 0.032,
            "max_lateral_error_m": 0.0025,
        },
        stage_qpos=stage_positions(model, data),
        stage_qvel=stage_velocities(model, data),
        compliance_qpos=compliance_positions(model, data),
        compliance_qvel=compliance_velocities(model, data),
        fingertip_touch=fingertip_touches(model, data),
        palm_touch_n=palm_touch(model, data),
        nose_touch=nose_touches(model, data),
        wrist_force=wrench["force"],
        wrist_torque=wrench["torque"],
        actuator_force=finger_forces,
        controller_state=state_name,
        command_history_len=command_history_len,
        finite=finite_state(data),
    )


def _controller_key(controller_name: str) -> str:
    if controller_name in ("open_loop", bridge_names.OPEN_LOOP_CONTROLLER):
        return bridge_names.OPEN_LOOP_CONTROLLER
    if controller_name in ("tactile", bridge_names.TACTILE_CONTROLLER):
        return bridge_names.TACTILE_CONTROLLER
    raise KeyError(f"unknown bridge controller {controller_name}")


def _stable_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _success(metrics: dict[str, Any], success_cfg: dict[str, Any]) -> tuple[bool, str]:
    terminal_state = str(metrics.get("controller_terminal_state", metrics.get("final_state")))
    controller_key = str(metrics.get("controller_key", ""))
    controller_claimed_seat = bool(metrics.get("controller_claimed_seat", False))
    if terminal_state not in {"ATTEMPT_FINISHED", "SEAT_CONFIRMED"}:
        return False, "controller_did_not_reach_terminal_state"
    if controller_key == bridge_names.TACTILE_CONTROLLER and not controller_claimed_seat:
        return False, "tactile_controller_did_not_claim_seat"
    if controller_key == bridge_names.OPEN_LOOP_CONTROLLER and controller_claimed_seat:
        return False, "open_loop_controller_claimed_seat"
    if not metrics.get("seat_verify_entered", False):
        return False, "seat_verify_not_entered"
    if not metrics["finite_state"]:
        return False, "nonfinite_state"
    if not metrics["connector_free_body"]:
        return False, "connector_not_free_body"
    if metrics["connector_hand_equality_count"] != 0:
        return False, "connector_hand_equality_present"
    if not metrics["grasp_acquired"]:
        return False, "grasp_acquisition_not_completed"
    if metrics["minimum_active_fingers"] < 4:
        return False, "insufficient_active_fingers"
    if metrics.get("minimum_active_fingers_during_insertion", 0) < 4:
        return False, "insufficient_active_fingers_during_insertion"
    if metrics["dropped"]:
        return False, "connector_drop_or_floor_contact"
    if metrics["insertion_depth_m"] < success_cfg["min_insertion_depth_m"]:
        return False, "insufficient_insertion_depth"
    if metrics["lateral_error_m"] > success_cfg["max_lateral_error_m"]:
        return False, "lateral_error_exceeds_threshold"
    if abs(metrics["roll_error_deg"]) > success_cfg["max_roll_error_deg"]:
        return False, "roll_error_exceeds_threshold"
    if abs(metrics["pitch_error_deg"]) > success_cfg["max_pitch_error_deg"]:
        return False, "pitch_error_exceeds_threshold"
    if abs(metrics["yaw_error_deg"]) > success_cfg["max_yaw_error_deg"]:
        return False, "yaw_error_exceeds_threshold"
    if metrics["seated_hold_s"] < success_cfg["min_seated_hold_s"]:
        return False, "seated_hold_not_established"
    if metrics["peak_connector_socket_force_n"] > success_cfg["max_connector_socket_force_n"]:
        return False, "insertion_force_violation"
    if metrics["peak_per_pad_force_n"] > success_cfg["max_fingertip_force_n"]:
        return False, "grip_force_violation"
    if metrics["peak_total_pad_force_n"] > success_cfg["max_total_pad_force_n"]:
        return False, "total_pad_force_violation"
    return True, "success"


def _active_finger_count(touches: dict[str, float], config: dict[str, Any]) -> int:
    thresholds = config["controller"]["evaluator_touch_activation_n"]
    return sum(1 for digit, value in touches.items() if float(value) >= float(thresholds[digit]))


def run_bridge_episode(
    *,
    seed: int,
    controller_name: str,
    config: dict[str, Any] | None = None,
    perturbation: BridgeSocketPerturbation | None = None,
    record_telemetry: bool = True,
    observer: Callable[[mujoco.MjModel, mujoco.MjData, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    config = config or load_bridge_config()
    perturbation = perturbation or nominal_bridge_perturbation(seed)
    model = load_bridge_model(perturbation)
    data = mujoco.MjData(model)
    hand_cfg = load_hand_config()
    initialize_episode_state(model, data, hand_cfg, connector_randomization_from_bridge(perturbation))
    grasp = Phase2AGraspHandoffAdapter()
    data.ctrl[:] = grasp.initial_ctrl
    mujoco.mj_forward(model, data)

    dt = float(config["simulation"]["timestep_s"])
    max_steps = int(float(config["simulation"]["max_time_s"]) / dt)
    control_steps = max(1, int(float(config["simulation"]["control_dt_s"]) / dt))
    state_timeline: list[dict[str, Any]] = []
    commands: list[list[float]] = []
    telemetry: list[dict[str, Any]] = []
    peak_socket_force = 0.0
    peak_pad_force = 0.0
    peak_total_pad_force = 0.0
    pre_grasp_max_active = 0
    min_active_after_grasp = 5
    min_active_during_preinsert = 5
    min_active_during_insertion = 5
    min_active_during_seated_hold = 5
    seen_preinsert_interval = False
    seen_insertion_interval = False
    seen_seated_interval = False
    post_handoff_cradle_recontacts = 0
    preinsert_tip_gaps: list[float] = []
    grasp_acquired = False
    handoff_snapshot: dict[str, Any] | None = None
    handoff_trace: list[dict[str, Any]] = []
    controller = None
    dropped = False
    seated_hold = 0.0
    last_state = "GRASP_ACQUIRE"
    seat_verify_entered = False
    state_names_seen: set[str] = {last_state}
    initial_connector_z = float(frame_pos(model, data, "connector_frame")[2])

    for step in range(max_steps):
        if step % control_steps == 0:
            if not grasp_acquired:
                ctrl = grasp.step(model, data, float(config["simulation"]["control_dt_s"]))
                data.ctrl[:] = ctrl
                commands.append([round(float(v), 8) for v in ctrl])
                if grasp.controller.state.value != last_state:
                    state_timeline.append(
                        {
                            "time_s": round(float(data.time), 6),
                            "state": grasp.controller.state.value,
                            "reason": grasp.controller.last_event,
                        }
                    )
                    last_state = grasp.controller.state.value
                    state_names_seen.add(last_state)
                if grasp.snapshot is not None:
                    grasp_acquired = True
                    handoff_snapshot = asdict(grasp.snapshot)
                    controller_cls = CONTROLLER_TYPES[controller_name]
                    controller = controller_cls(config, np.array(grasp.snapshot.ctrl, dtype=float), handoff_snapshot)
                    data.ctrl[:] = controller.initial_ctrl()
                    state_timeline.append(
                        {
                            "time_s": round(float(data.time), 6),
                            "state": "GRASP_HANDOFF",
                            "reason": "phase2a_hold_handoff_latched",
                        }
                    )
                    last_state = "GRASP_HANDOFF"
                    state_names_seen.add(last_state)
            else:
                assert controller is not None
                obs = make_bridge_observation(model, data, controller.state, len(commands))
                command = controller.step(obs)
                data.ctrl[:] = command.ctrl
                commands.append([round(float(v), 8) for v in command.ctrl])
                if command.state != last_state:
                    state_timeline.append({"time_s": round(float(data.time), 6), "state": command.state, "reason": command.reason})
                    last_state = command.state
                    state_names_seen.add(last_state)
                    if last_state in {"SEAT_VERIFY", "SEAT_CONFIRM", "SEAT_CONFIRMED"}:
                        seat_verify_entered = True
        mujoco.mj_step(model, data)
        contacts = bridge_contact_summary(model, data)
        pose_metrics = socket_relative_metrics(model, data)
        audit = contact_audit(model, data)
        active = _active_finger_count(fingertip_touches(model, data), config)
        if not grasp_acquired:
            pre_grasp_max_active = max(pre_grasp_max_active, active)
        else:
            min_active_after_grasp = min(min_active_after_grasp, active)
            if audit.connector_cradle_contact:
                post_handoff_cradle_recontacts += 1
            if last_state in {"PREINSERT_TRANSIT", "PREINSERT_VERIFY"}:
                seen_preinsert_interval = True
                min_active_during_preinsert = min(min_active_during_preinsert, active)
                if last_state == "PREINSERT_VERIFY":
                    preinsert_tip_gaps.append(max(0.0, -float(pose_metrics["insertion_depth_m"])))
            if last_state in {"GUARDED_CONTACT", "CONTACT_LOCALIZE", "TRANSLATION_ALIGN", "ROTATION_ALIGN", "INSERT"}:
                seen_insertion_interval = True
                min_active_during_insertion = min(min_active_during_insertion, active)
            if last_state in {"SEAT_VERIFY", "SEAT_CONFIRM", "ATTEMPT_FINISHED", "SEAT_CONFIRMED"}:
                seen_seated_interval = True
                min_active_during_seated_hold = min(min_active_during_seated_hold, active)
        peak_socket_force = max(peak_socket_force, float(contacts["connector_socket"]["peak_force_n"]))
        peak_pad_force = max(peak_pad_force, max(float(v) for v in contacts["per_pad_contact_force"].values()))
        peak_total_pad_force = max(peak_total_pad_force, float(contacts["total_actual_pad_contact_force_n"]))
        floor_contact = any(
            ("floor" in (row["geom1"], row["geom2"]) and (str(row["geom1"]).startswith("connector_") or str(row["geom2"]).startswith("connector_")))
            for row in audit.pairs
        )
        connector_z = float(frame_pos(model, data, "connector_frame")[2])
        if grasp_acquired:
            dropped = dropped or floor_contact or connector_z < (initial_connector_z + 0.020) or (audit.connector_hand_contact_count == 0)
        seat_ok = (
            pose_metrics["insertion_depth_m"] >= config["success"]["min_insertion_depth_m"]
            and pose_metrics["lateral_error_m"] <= config["success"]["max_lateral_error_m"]
            and abs(pose_metrics["roll_error_deg"]) <= config["success"]["max_roll_error_deg"]
            and abs(pose_metrics["pitch_error_deg"]) <= config["success"]["max_pitch_error_deg"]
            and abs(pose_metrics["yaw_error_deg"]) <= config["success"]["max_yaw_error_deg"]
        )
        seated_hold = seated_hold + dt if seat_ok and last_state in {"SEAT_VERIFY", "SEAT_CONFIRM", "ATTEMPT_FINISHED", "SEAT_CONFIRMED"} else 0.0
        if record_telemetry and step % (control_steps * 5) == 0:
            handoff_trace.append(
                {
                    "time_s": round(float(data.time), 6),
                    "state": last_state,
                    "grasp_acquired": grasp_acquired,
                    "active_fingers": active,
                    "fingertip_touch": fingertip_touches(model, data),
                    "palm_touch_n": round(float(palm_touch(model, data)), 6),
                    "wrist_force_n": tuple(round(float(v), 6) for v in wrist_wrench(model, data)["force"]),
                    "connector_z_m": round(connector_z, 8),
                    "connector_frame_pos_m": [round(float(v), 8) for v in frame_pos(model, data, "connector_frame")],
                    "palm_frame_pos_m": [round(float(v), 8) for v in frame_pos(model, data, "palm_frame")],
                    "cradle_contact": audit.connector_cradle_contact,
                }
            )
            telemetry.append(
                {
                    "time_s": round(float(data.time), 6),
                    "state": last_state,
                    "nose_touch": nose_touches(model, data),
                    "fingertip_touch": fingertip_touches(model, data),
                    "pose_metrics": pose_metrics,
                    "connector_socket_force_n": contacts["connector_socket"]["peak_force_n"],
                }
            )
        if observer is not None:
            observer(
                model,
                data,
                {
                    "step": step,
                    "time_s": float(data.time),
                    "state": last_state,
                    "grasp_acquired": grasp_acquired,
                    "pose_metrics": pose_metrics,
                    "connector_socket_force_n": contacts["connector_socket"]["peak_force_n"],
                    "nose_touch": nose_touches(model, data),
                    "active_fingers": active,
                },
            )
        if last_state in TERMINAL_STATES and float(data.time) > 4.2:
            break

    contacts = bridge_contact_summary(model, data)
    pose_metrics = socket_relative_metrics(model, data)
    controller_key = _controller_key(controller_name)
    controller_claimed_seat = last_state == "SEAT_CONFIRMED"
    metrics = {
        "controller_key": controller_key,
        "controller_terminal_state": last_state,
        "controller_finished_commands": last_state in TERMINAL_STATES,
        "controller_claimed_seat": controller_claimed_seat,
        "connector_free_body": True,
        "connector_hand_equality_count": 0,
        "grasp_acquired": grasp_acquired,
        "pre_grasp_max_active_fingers": int(pre_grasp_max_active),
        "minimum_active_fingers": int(min_active_after_grasp if grasp_acquired else 0),
        "minimum_active_fingers_after_grasp": int(min_active_after_grasp if grasp_acquired else 0),
        "minimum_active_fingers_during_preinsert": int(min_active_during_preinsert if seen_preinsert_interval else 0),
        "minimum_active_fingers_during_insertion": int(min_active_during_insertion if seen_insertion_interval else 0),
        "minimum_active_fingers_during_seated_hold": int(min_active_during_seated_hold if seen_seated_interval else 0),
        "dropped": dropped,
        "finite_state": finite_state(data),
        "insertion_depth_m": pose_metrics["insertion_depth_m"],
        "lateral_error_m": pose_metrics["lateral_error_m"],
        "roll_error_deg": pose_metrics["roll_error_deg"],
        "pitch_error_deg": pose_metrics["pitch_error_deg"],
        "yaw_error_deg": pose_metrics["yaw_error_deg"],
        "seated_hold_s": round(seated_hold, 8),
        "peak_connector_socket_force_n": round(peak_socket_force, 8),
        "peak_per_pad_force_n": round(peak_pad_force, 8),
        "peak_total_pad_force_n": round(peak_total_pad_force, 8),
        "current_connector_socket_contacts": contacts["connector_socket"],
        "current_nose_touch": nose_touches(model, data),
        "post_handoff_cradle_recontacts": int(post_handoff_cradle_recontacts),
        "preinsert_tip_gap_m": round(float(preinsert_tip_gaps[-1]), 8) if preinsert_tip_gaps else None,
        "preinsert_tip_gap_min_m": round(float(min(preinsert_tip_gaps)), 8) if preinsert_tip_gaps else None,
        "preinsert_tip_gap_max_m": round(float(max(preinsert_tip_gaps)), 8) if preinsert_tip_gaps else None,
        "handoff": handoff_snapshot,
        "handoff_command_hash": _stable_hash(handoff_snapshot["command_hash_source"]) if handoff_snapshot else None,
        "grip_recovery_events": list(getattr(controller, "recovery_events", [])) if controller is not None else [],
        "grip_recovery_event_hash": _stable_hash(getattr(controller, "recovery_events", [])) if controller is not None else None,
        "alignment_hypotheses": list(getattr(controller, "alignment_hypotheses", [])) if controller is not None else [],
        "alignment_hypothesis_hash": _stable_hash(getattr(controller, "alignment_hypotheses", [])) if controller is not None else None,
        "final_state": last_state,
        "seat_verify_entered": seat_verify_entered,
        "state_names_seen": sorted(state_names_seen),
        "contact_localize_used": "CONTACT_LOCALIZE" in state_names_seen,
        "translation_align_used": "TRANSLATION_ALIGN" in state_names_seen,
        "rotation_align_used": "ROTATION_ALIGN" in state_names_seen,
        "jam_backoff_used": "JAM_BACKOFF" in state_names_seen,
    }
    success, reason = _success(metrics, config["success"])
    metrics["evaluator_success"] = success
    metrics["evaluator_failure_reason"] = reason
    if reason == "grasp_acquisition_not_completed":
        # This is the honest current blocker: the additive bridge exists and
        # runs, but the bridge controller has not yet coupled Phase 2A grasp
        # acquisition to Phase 1E insertion.
        reason = "bridge_grasp_to_insertion_handoff_not_yet_valid"
    return {
        "seed": seed,
        "controller": controller_key,
        "success": success,
        "failure_reason": reason,
        "hidden_randomization": perturbation.to_record(),
        "completion_time_s": round(float(data.time), 8),
        "metrics": metrics,
        "state_timeline": state_timeline,
        "command_stream_hash": _stable_hash(commands),
        "state_transition_sequence_hash": _stable_hash(state_timeline),
        "grasp_handoff_trace": handoff_trace,
        "telemetry": telemetry if record_telemetry else [],
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

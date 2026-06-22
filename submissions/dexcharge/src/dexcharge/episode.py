from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np

from .config import Phase1Config, load_config
from .controller import (
    BlindTactileController,
    ControllerObservation,
    ControllerState,
    OpenLoopBaseline,
)
from .scene import Perturbation, SceneVariant, id_for, load_model, new_data, perturbation_from_seed
from .sensors import (
    actuator_forces,
    compliance_velocities,
    compliance_positions,
    contact_summary,
    finite_state,
    insertion_metrics,
    stage_positions,
    stage_velocities,
    touch_vector,
    wrist_wrench,
)


CONTROLLER_TYPES = {
    "baseline": OpenLoopBaseline,
    "tactile": BlindTactileController,
    "OpenLoopBaseline": OpenLoopBaseline,
    "BlindTactileController": BlindTactileController,
}

StepObserver = Callable[[dict[str, Any]], None]


def initialize_episode_state(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Legal narrow initializer: called before the first mj_step only."""

    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    initial_ctrl = np.array([-0.020, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    data.ctrl[:] = initial_ctrl
    for index, joint_name in enumerate(("stage_x", "stage_y", "stage_z", "stage_roll", "stage_pitch", "stage_yaw")):
        joint_id = id_for(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        qpos_adr = int(model.jnt_qposadr[joint_id])
        data.qpos[qpos_adr] = initial_ctrl[index]
    mujoco.mj_forward(model, data)


def make_observation(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    time_s: float,
    finite: bool,
) -> ControllerObservation:
    touches = touch_vector(model, data)
    compliance = compliance_positions(model, data)
    compliance_vel = compliance_velocities(model, data)
    act_forces = actuator_forces(model, data)
    contacts = contact_summary(model, data)
    stage = stage_positions(model, data)
    stage_vel = stage_velocities(model, data)
    wrench = wrist_wrench(model, data)
    estimated_insertion = max(0.0, stage[0] + compliance["x"] - 0.006)
    return ControllerObservation(
        time_s=time_s,
        stage_qpos=tuple(float(v) for v in stage),
        stage_qvel=tuple(float(v) for v in stage_vel),
        touch_left_n=touches["left"],
        touch_right_n=touches["right"],
        touch_top_n=touches["top"],
        touch_bottom_n=touches["bottom"],
        compliance_qpos=(
            compliance["x"],
            compliance["y"],
            compliance["z"],
            compliance["roll"],
            compliance["pitch"],
            compliance["yaw"],
        ),
        compliance_qvel=(
            compliance_vel["x"],
            compliance_vel["y"],
            compliance_vel["z"],
            compliance_vel["roll"],
            compliance_vel["pitch"],
            compliance_vel["yaw"],
        ),
        wrist_force=wrench["force"],
        wrist_torque=wrench["torque"],
        actuator_force=(act_forces["x"], act_forces["y"], act_forces["z"]),
        connector_contact_count=contacts.connector_contact_count,
        estimated_insertion_m=estimated_insertion,
        finite=finite,
    )


def _success_candidate(metrics: dict[str, float], peak_force: float, cfg: Phase1Config, finite: bool) -> bool:
    return bool(
        finite
        and metrics["insertion_depth_m"] >= cfg.success.min_insertion_depth_m
        and metrics["lateral_error_m"] <= cfg.success.max_lateral_error_m
        and abs(metrics["roll_error_deg"]) <= cfg.success.max_roll_error_deg
        and abs(metrics["pitch_error_deg"]) <= cfg.success.max_pitch_yaw_error_deg
        and abs(metrics["yaw_error_deg"]) <= cfg.success.max_pitch_yaw_error_deg
        and peak_force <= cfg.success.max_contact_force_n
    )


def run_episode(
    *,
    seed: int,
    controller_name: str,
    config: Phase1Config | None = None,
    record_telemetry: bool = True,
    output_variant_xml: str | Path | None = None,
    perturbation_override: Perturbation | None = None,
    scene_variant: SceneVariant | None = None,
    step_observer: StepObserver | None = None,
) -> dict[str, Any]:
    cfg = config or load_config()
    perturbation = perturbation_override or perturbation_from_seed(seed, cfg.perturbation)
    model = load_model(perturbation, scene_variant)
    data = new_data(model)
    initialize_episode_state(model, data)

    controller_cls = CONTROLLER_TYPES[controller_name]
    controller = controller_cls(cfg.controller)
    controller.reset()

    if output_variant_xml is not None:
        from .scene import write_variant

        write_variant(output_variant_xml, perturbation, scene_variant)

    dt = cfg.simulation.timestep_s
    control_steps = max(1, int(round(cfg.simulation.control_dt_s / dt)))
    max_steps = int(round(cfg.simulation.max_time_s / dt))
    seated_hold_s = 0.0
    peak_force = 0.0
    impulse_proxy = 0.0
    effort_proxy = 0.0
    finite_pass = True
    force_threshold_violation = False
    forbidden_pose_teleport = False
    sensor_active = False
    reason = "time_budget_exhausted"
    completion_time_s: float | None = None
    state_timeline: list[dict[str, Any]] = []
    command_stream: list[dict[str, Any]] = []
    sample_stream: list[dict[str, Any]] = []

    last_state: ControllerState | None = None
    last_cmd = data.ctrl.copy()
    start_wall = time.perf_counter()

    for step in range(max_steps):
        now = float(data.time)
        finite = finite_state(data)
        finite_pass = finite_pass and finite
        obs = make_observation(model, data, now, finite)
        if step % control_steps == 0:
            cmd = controller.step(obs)
            last_cmd = cmd.ctrl.copy()
            data.ctrl[:] = cmd.ctrl
            if cmd.state != last_state or cmd.event:
                state_timeline.append(
                    {
                        "time_s": round(now, 5),
                        "state": cmd.state.value,
                        "event": cmd.event,
                    }
                )
                last_state = cmd.state
            command_stream.append(
                {
                    "time_s": round(now, 5),
                    "ctrl": [round(float(v), 7) for v in cmd.ctrl],
                    "state": cmd.state.value,
                    "event": cmd.event,
                }
            )
        mujoco.mj_step(model, data)
        metrics = insertion_metrics(model, data)
        contacts = contact_summary(model, data)
        touches = touch_vector(model, data)
        compliance = compliance_positions(model, data)
        act_forces = actuator_forces(model, data)
        peak_force = max(peak_force, contacts.peak_force_n)
        impulse_proxy += contacts.total_force_n * dt
        effort_proxy += (abs(act_forces["x"]) + abs(act_forces["y"]) + abs(act_forces["z"])) * dt
        sensor_active = sensor_active or any(value > 0.001 for value in touches.values())
        if contacts.peak_force_n > cfg.success.max_contact_force_n:
            force_threshold_violation = True
        if not finite_state(data):
            finite_pass = False
            reason = "nonfinite_state"
            break
        if _success_candidate(metrics, peak_force, cfg, finite_pass):
            seated_hold_s += dt
        else:
            seated_hold_s = 0.0
        if record_telemetry and step % control_steps == 0:
            sample_stream.append(
                {
                    "time_s": round(float(data.time), 5),
                    "touch": {k: round(float(v), 6) for k, v in touches.items()},
                    "compliance": {k: round(float(v), 7) for k, v in compliance.items()},
                    "insertion_depth_m": round(metrics["insertion_depth_m"], 7),
                    "lateral_error_m": round(metrics["lateral_error_m"], 7),
                    "roll_error_deg": round(metrics["roll_error_deg"], 5),
                    "pitch_error_deg": round(metrics["pitch_error_deg"], 5),
                    "yaw_error_deg": round(metrics["yaw_error_deg"], 5),
                    "peak_contact_force_step_n": round(contacts.peak_force_n, 6),
                    "contact_count": contacts.contact_count,
                }
            )
        if step_observer is not None:
            step_observer(
                {
                    "terminal": False,
                    "model": model,
                    "data": data,
                    "step": step,
                    "time_s": float(data.time),
                    "controller_state": controller.state.value,
                    "last_command": [float(v) for v in last_cmd],
                    "metrics": {k: float(v) for k, v in metrics.items()},
                    "touch": {k: float(v) for k, v in touches.items()},
                    "compliance": {k: float(v) for k, v in compliance.items()},
                    "peak_contact_force_n": float(peak_force),
                    "recovery_count": int(controller.recovery_count),
                    "soft_backoff_count": int(getattr(controller, "soft_backoff_count", 0)),
                    "outcome": None,
                }
            )
        if seated_hold_s >= cfg.simulation.settle_time_s:
            reason = "success_hold_satisfied"
            completion_time_s = float(data.time)
            break
        if controller.state == ControllerState.FAIL:
            reason = controller.last_event or "controller_fail"
            break

    wall_runtime_s = time.perf_counter() - start_wall
    final_metrics = insertion_metrics(model, data)
    success = (
        reason == "success_hold_satisfied"
        and finite_pass
        and not force_threshold_violation
        and not forbidden_pose_teleport
    )
    if not success and reason == "time_budget_exhausted":
        if force_threshold_violation:
            reason = "force_threshold_violation"
        elif not sensor_active and controller_cls is BlindTactileController:
            reason = "no_touch_activation"
        elif final_metrics["insertion_depth_m"] < cfg.success.min_insertion_depth_m:
            reason = "insufficient_insertion_depth"
        elif final_metrics["lateral_error_m"] > cfg.success.max_lateral_error_m:
            reason = "lateral_error_too_high"
        elif abs(final_metrics["roll_error_deg"]) > cfg.success.max_roll_error_deg:
            reason = "roll_error_too_high"
        else:
            reason = "orientation_or_hold_failed"

    record: dict[str, Any] = {
        "seed": seed,
        "controller": controller_cls.name,
        "true_perturbation": perturbation.to_record(),
        "success": success,
        "failure_reason": "success" if success else reason,
        "completion_time_s": completion_time_s,
        "final_time_s": round(float(data.time), 6),
        "state_timeline": state_timeline,
        "stage_commands": command_stream,
        "telemetry": sample_stream,
        "final_metrics": {k: round(float(v), 8) for k, v in final_metrics.items()},
        "peak_contact_force_n": round(float(peak_force), 8),
        "integrated_contact_force_time": round(float(impulse_proxy), 8),
        "actuator_effort_proxy": round(float(effort_proxy), 8),
        "search_distance_m": round(float(controller.search_distance_m), 8),
        "recovery_count": int(controller.recovery_count),
        "soft_backoff_count": int(getattr(controller, "soft_backoff_count", 0)),
        "sensor_active": bool(sensor_active),
        "finite_state": bool(finite_pass),
        "force_threshold_violation": bool(force_threshold_violation),
        "forbidden_pose_teleport": bool(forbidden_pose_teleport),
        "wall_runtime_s": round(float(wall_runtime_s), 6),
        "config_hash": cfg.hash,
    }
    if step_observer is not None:
        terminal_touches = touch_vector(model, data)
        terminal_compliance = compliance_positions(model, data)
        step_observer(
            {
                "terminal": True,
                "model": model,
                "data": data,
                "step": int(round(float(data.time) / dt)),
                "time_s": float(data.time),
                "controller_state": controller.state.value,
                "last_command": [float(v) for v in last_cmd],
                "metrics": {k: float(v) for k, v in final_metrics.items()},
                "touch": {k: float(v) for k, v in terminal_touches.items()},
                "compliance": {k: float(v) for k, v in terminal_compliance.items()},
                "peak_contact_force_n": float(peak_force),
                "recovery_count": int(controller.recovery_count),
                "soft_backoff_count": int(getattr(controller, "soft_backoff_count", 0)),
                "outcome": {
                    "success": bool(success),
                    "failure_reason": record["failure_reason"],
                    "completion_time_s": completion_time_s,
                    "final_time_s": record["final_time_s"],
                },
                "record": record,
            }
        )
    return record


def run_pair(seed: int, config: Phase1Config | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = config or load_config()
    baseline = run_episode(seed=seed, controller_name="baseline", config=cfg)
    tactile = run_episode(seed=seed, controller_name="tactile", config=cfg)
    return baseline, tactile


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

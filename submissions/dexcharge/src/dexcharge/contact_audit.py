from __future__ import annotations

from collections import defaultdict
from typing import Any

import mujoco
import numpy as np

from .config import Phase1Config
from .episode import CONTROLLER_TYPES, initialize_episode_state, make_observation
from .scene import Perturbation, SceneVariant, load_model, new_data
from .sensors import contact_pair_rows, contact_summary, finite_state, insertion_metrics, touch_vector, wrist_wrench


def rollout_contact_audit(
    *,
    perturbation: Perturbation,
    controller_name: str,
    config: Phase1Config,
    max_time_s: float | None = None,
    scene_variant: SceneVariant | None = None,
) -> dict[str, Any]:
    model = load_model(perturbation, scene_variant)
    data = new_data(model)
    initialize_episode_state(model, data)
    controller = CONTROLLER_TYPES[controller_name](config.controller)
    controller.reset()
    dt = config.simulation.timestep_s
    control_steps = max(1, int(round(config.simulation.control_dt_s / dt)))
    max_steps = int(round((max_time_s or config.simulation.max_time_s) / dt))
    pair_max: dict[str, float] = defaultdict(float)
    peak_rows: list[dict[str, object]] = []
    peak_force = 0.0
    command_deltas: list[list[float]] = []
    last_ctrl = data.ctrl.copy()
    selected_trace: list[dict[str, Any]] = []
    for step in range(max_steps):
        if step % control_steps == 0:
            obs = make_observation(model, data, float(data.time), finite_state(data))
            command = controller.step(obs)
            command_deltas.append([float(v) for v in np.abs(command.ctrl - last_ctrl)])
            last_ctrl = command.ctrl.copy()
            data.ctrl[:] = command.ctrl
        mujoco.mj_step(model, data)
        rows = contact_pair_rows(model, data)
        for row in rows:
            pair = str(row["pair"])
            pair_max[pair] = max(pair_max[pair], float(row["force_norm_n"]))
        summary = contact_summary(model, data)
        if summary.peak_force_n > peak_force:
            peak_force = summary.peak_force_n
            peak_rows = rows
        if step % (control_steps * 10) == 0:
            metrics = insertion_metrics(model, data)
            selected_trace.append(
                {
                    "time_s": round(float(data.time), 4),
                    "state": controller.state.value,
                    "ctrl": [round(float(v), 6) for v in data.ctrl],
                    "touch": {k: round(float(v), 6) for k, v in touch_vector(model, data).items()},
                    "wrist": {k: [round(float(v), 6) for v in vals] for k, vals in wrist_wrench(model, data).items()},
                    "contact_pairs": rows,
                    "insertion_depth_m": round(float(metrics["insertion_depth_m"]), 6),
                    "lateral_error_m": round(float(metrics["lateral_error_m"]), 6),
                    "roll_error_deg": round(float(metrics["roll_error_deg"]), 4),
                    "pitch_error_deg": round(float(metrics["pitch_error_deg"]), 4),
                    "yaw_error_deg": round(float(metrics["yaw_error_deg"]), 4),
                }
            )
    max_delta = [max((delta[i] for delta in command_deltas), default=0.0) for i in range(6)]
    return {
        "controller": controller_name,
        "perturbation": perturbation.to_record(),
        "peak_force_n": peak_force,
        "peak_contact_rows": peak_rows,
        "pair_max_force_n": dict(sorted(pair_max.items())),
        "max_command_delta": max_delta,
        "trace": selected_trace,
    }

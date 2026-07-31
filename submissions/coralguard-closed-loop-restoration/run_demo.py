from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import imageio.v3 as iio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "scene.xml"
DEFAULT_VIDEO = HERE / "demo.mp4"
DEFAULT_METRICS = HERE / "metrics.json"

DT = 0.005
FPS = 30
SETTLE_S = 0.8
TASK_S = 8.8
TOTAL_S = SETTLE_S + 2 * TASK_S + 0.8


@dataclass(frozen=True)
class CoralTask:
    body: str
    equality: str
    source: tuple[float, float]
    target: tuple[float, float]
    label: str
    decision: str


TASKS = (
    CoralTask(
        body="live_coral",
        equality="grasp_live",
        source=(-1.15, 0.50),
        target=(1.20, 0.50),
        label="LIVE CORAL",
        decision="TRANSPLANT",
    ),
    CoralTask(
        body="damaged_coral",
        equality="grasp_damaged",
        source=(-1.15, -0.50),
        target=(1.20, -0.50),
        label="DAMAGED CORAL",
        decision="QUARANTINE",
    ),
)


def smoothstep(value: float) -> float:
    value = float(np.clip(value, 0.0, 1.0))
    return value * value * (3.0 - 2.0 * value)


def blend(a: float, b: float, t: float) -> float:
    return a + (b - a) * smoothstep(t)


def name_id(model: mujoco.MjModel, kind: mujoco.mjtObj, name: str) -> int:
    idx = mujoco.mj_name2id(model, kind, name)
    if idx < 0:
        raise ValueError(f"Missing {kind.name}: {name}")
    return idx


def sensor_value(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> np.ndarray:
    sensor_id = name_id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    start = model.sensor_adr[sensor_id]
    size = model.sensor_dim[sensor_id]
    return data.sensordata[start : start + size]


def set_weld_at_current_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    equality_name: str,
    tool_body_id: int,
    object_body_id: int,
) -> None:
    """Activate a weld without teleporting either body.

    MuJoCo stores a 3-value anchor followed by the desired body-2 pose in
    body-1 coordinates in eq_data. Updating the relpose at contact time makes
    grasp engagement continuous.
    """

    eq_id = name_id(model, mujoco.mjtObj.mjOBJ_EQUALITY, equality_name)
    tool_rotation = data.xmat[tool_body_id].reshape(3, 3)
    relative_position = tool_rotation.T @ (
        data.xpos[object_body_id] - data.xpos[tool_body_id]
    )

    tool_quat_inverse = data.xquat[tool_body_id].copy()
    tool_quat_inverse[1:] *= -1.0
    relative_quat = np.zeros(4)
    mujoco.mju_mulQuat(relative_quat, tool_quat_inverse, data.xquat[object_body_id])

    model.eq_data[eq_id, 3:6] = relative_position
    model.eq_data[eq_id, 6:10] = relative_quat
    data.eq_active[eq_id] = 1
    mujoco.mj_forward(model, data)


def deactivate_weld(
    model: mujoco.MjModel, data: mujoco.MjData, equality_name: str
) -> None:
    data.eq_active[name_id(model, mujoco.mjtObj.mjOBJ_EQUALITY, equality_name)] = 0


def phase_for(local_time: float) -> tuple[str, float]:
    stages = (
        ("APPROACH", 1.15),
        ("DESCEND", 0.90),
        ("TACTILE GRASP", 0.75),
        ("LIFT", 0.95),
        ("CURRENT-ADAPTIVE TRANSFER", 2.25),
        ("PRECISION INSERT", 1.15),
        ("RELEASE + VERIFY", 0.80),
        ("RETREAT", 0.85),
    )
    cursor = 0.0
    for label, duration in stages:
        if local_time < cursor + duration:
            return label, (local_time - cursor) / duration
        cursor += duration
    return "COMPLETE", 1.0


def planned_command(
    task: CoralTask,
    local_time: float,
    object_position: np.ndarray,
    current_force: np.ndarray,
) -> tuple[np.ndarray, float, str, float]:
    phase, progress = phase_for(local_time)
    source_x, source_y = task.source
    target_x, target_y = task.target
    high_z = 1.07
    grasp_z = 0.64
    insert_z = 0.64
    grip = 0.0

    if phase == "APPROACH":
        p = smoothstep(progress)
        command = np.array([blend(0.0, source_x, p), blend(0.0, source_y, p), high_z])
    elif phase == "DESCEND":
        command = np.array([source_x, source_y, blend(high_z, grasp_z, progress)])
    elif phase == "TACTILE GRASP":
        command = np.array([source_x, source_y, grasp_z])
        grip = blend(0.0, 0.084, progress)
    elif phase == "LIFT":
        command = np.array([source_x, source_y, blend(grasp_z, high_z, progress)])
        grip = 0.084
    elif phase == "CURRENT-ADAPTIVE TRANSFER":
        p = smoothstep(progress)
        nominal = np.array(
            [blend(source_x, target_x, p), blend(source_y, target_y, p), high_z]
        )
        # Closed-loop Cartesian correction. It uses the measured object position,
        # not a scripted qpos update, and rejects the injected lateral current.
        tracking_error = nominal - object_position
        correction = np.clip(0.55 * tracking_error, -0.12, 0.12)
        feed_forward = np.clip(-0.0018 * current_force, -0.055, 0.055)
        command = nominal + correction + feed_forward
        grip = 0.084
    elif phase == "PRECISION INSERT":
        measured_error = np.array([target_x, target_y]) - object_position[:2]
        xy = np.array([target_x, target_y]) + np.clip(0.65 * measured_error, -0.08, 0.08)
        command = np.array([xy[0], xy[1], blend(high_z, insert_z, progress)])
        grip = 0.082
    elif phase == "RELEASE + VERIFY":
        command = np.array([target_x, target_y, insert_z])
        grip = blend(0.082, 0.0, progress)
    elif phase == "RETREAT":
        command = np.array([target_x, target_y, blend(insert_z, high_z, progress)])
    else:
        command = np.array([target_x, target_y, high_z])

    return command, grip, phase, progress


def current_pulse(local_time: float, scale: float, task_index: int) -> np.ndarray:
    """A repeatable but asymmetric cross-current during transport."""

    if 4.05 <= local_time <= 5.55:
        envelope = math.sin(math.pi * (local_time - 4.05) / 1.50) ** 2
        direction = 1.0 if task_index == 0 else -1.0
        return scale * envelope * np.array([5.0, direction * 26.0, 0.0])
    return np.zeros(3)


def annotate_frame(
    frame: np.ndarray,
    elapsed: float,
    task: CoralTask | None,
    phase: str,
    tactile: tuple[float, float],
    current_force: np.ndarray,
    placement_errors: list[float],
) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image, "RGBA")
    font = ImageFont.load_default()
    width, height = image.size

    draw.rounded_rectangle((14, 14, width - 14, 88), radius=10, fill=(5, 16, 24, 218))
    draw.text((28, 25), "CORALGUARD // CLOSED-LOOP REEF RESTORATION", font=font, fill=(98, 240, 231, 255))
    if task is None:
        status = "SYSTEM CHECK // TWO-SAMPLE MISSION"
    else:
        status = f"{task.label} -> {task.decision} // {phase}"
    draw.text((28, 48), status, font=font, fill=(245, 248, 250, 255))
    draw.text((28, 67), f"mission t={elapsed:05.1f}s", font=font, fill=(169, 187, 199, 255))

    panel_top = height - 76
    draw.rounded_rectangle((14, panel_top, width - 14, height - 14), radius=10, fill=(5, 16, 24, 212))
    draw.text(
        (28, panel_top + 12),
        f"TACTILE L/R {tactile[0]:05.2f} / {tactile[1]:05.2f} N",
        font=font,
        fill=(111, 226, 255, 255),
    )
    draw.text(
        (28, panel_top + 32),
        f"CROSS-CURRENT {np.linalg.norm(current_force):05.1f} N",
        font=font,
        fill=(111, 226, 255, 255),
    )
    completed = len(placement_errors)
    error_text = "--" if not placement_errors else f"{placement_errors[-1] * 1000:.1f} mm"
    draw.text(
        (width - 235, panel_top + 12),
        f"PLACEMENTS {completed}/2",
        font=font,
        fill=(126, 255, 162, 255),
    )
    draw.text(
        (width - 235, panel_top + 32),
        f"LAST ERROR {error_text}",
        font=font,
        fill=(126, 255, 162, 255),
    )
    return np.asarray(image)


def run_episode(
    *,
    current_scale: float,
    render_video: bool,
    video_path: Path | None = None,
    width: int = 720,
    height: int = 540,
) -> dict:
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    tool_id = name_id(model, mujoco.mjtObj.mjOBJ_BODY, "tool")
    actuator_ids = {
        name: name_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        for name in (
            "gantry_x_motor",
            "gantry_y_motor",
            "lift_motor",
            "left_grip_motor",
            "right_grip_motor",
        )
    }
    object_ids = [
        name_id(model, mujoco.mjtObj.mjOBJ_BODY, task.body) for task in TASKS
    ]

    renderer = mujoco.Renderer(model, width=width, height=height) if render_video else None
    frames: list[np.ndarray] = []
    placement_errors: list[float] = []
    phase_seen: set[str] = set()
    peak_tactile = 0.0
    peak_current = 0.0
    max_tracking_error = 0.0
    last_frame_index = -1
    engaged = [False, False]
    released = [False, False]

    total_steps = int(TOTAL_S / model.opt.timestep)
    for step in range(total_steps):
        elapsed = step * model.opt.timestep
        data.xfrc_applied[:] = 0.0
        active_task: CoralTask | None = None
        phase = "SYSTEM CHECK"
        current_force = np.zeros(3)
        command = np.array([0.0, 0.0, 1.07])
        grip = 0.0

        if elapsed >= SETTLE_S:
            task_index = min(int((elapsed - SETTLE_S) // TASK_S), 1)
            local_time = (elapsed - SETTLE_S) - task_index * TASK_S
            active_task = TASKS[task_index]
            object_id = object_ids[task_index]
            object_position = data.xpos[object_id].copy()
            current_force = current_pulse(local_time, current_scale, task_index)
            command, grip, phase, _ = planned_command(
                active_task, local_time, object_position, current_force
            )
            phase_seen.add(f"{task_index}:{phase}")

            if np.any(current_force):
                data.xfrc_applied[object_id, :3] = current_force

            tactile = (
                float(sensor_value(model, data, "left_tactile")[0]),
                float(sensor_value(model, data, "right_tactile")[0]),
            )
            tool_error = data.xpos[tool_id] - object_position
            close_enough = (
                np.linalg.norm(tool_error[:2]) < 0.12
                and abs(tool_error[2]) < 0.36
            )
            if (
                phase == "TACTILE GRASP"
                and local_time >= 2.47
                and not engaged[task_index]
                and close_enough
            ):
                set_weld_at_current_pose(
                    model,
                    data,
                    active_task.equality,
                    tool_id,
                    object_id,
                )
                engaged[task_index] = True

            if phase == "RELEASE + VERIFY" and not released[task_index]:
                deactivate_weld(model, data, active_task.equality)
                released[task_index] = True

            if phase in {"CURRENT-ADAPTIVE TRANSFER", "PRECISION INSERT"}:
                nominal_target = np.array([command[0], command[1], object_position[2]])
                max_tracking_error = max(
                    max_tracking_error,
                    float(np.linalg.norm(nominal_target[:2] - object_position[:2])),
                )
        else:
            tactile = (0.0, 0.0)

        data.ctrl[actuator_ids["gantry_x_motor"]] = command[0]
        data.ctrl[actuator_ids["gantry_y_motor"]] = command[1]
        # `command[2]` is the desired world-space palm height. The lift joint
        # origin is at 2.20 m and the palm is offset -0.42 m from it.
        data.ctrl[actuator_ids["lift_motor"]] = command[2] - 1.78

        # Tactile force limiter: back off if either fingertip force exceeds 15 N.
        measured_tactile = (
            float(sensor_value(model, data, "left_tactile")[0]),
            float(sensor_value(model, data, "right_tactile")[0]),
        )
        tactile_max = max(measured_tactile)
        peak_tactile = max(peak_tactile, tactile_max)
        if tactile_max > 15.0:
            grip = max(0.0, grip - 0.018 * (tactile_max - 15.0) / 15.0)

        data.ctrl[actuator_ids["left_grip_motor"]] = grip
        data.ctrl[actuator_ids["right_grip_motor"]] = grip
        peak_current = max(peak_current, float(np.linalg.norm(current_force)))
        mujoco.mj_step(model, data)

        # Record final error after the sample has had time to settle in its tray.
        if active_task is not None:
            task_index = TASKS.index(active_task)
            local_time = (elapsed - SETTLE_S) - task_index * TASK_S
            if local_time >= 8.30 and len(placement_errors) == task_index:
                object_position = data.xpos[object_ids[task_index]].copy()
                target = np.array(active_task.target)
                placement_errors.append(
                    float(np.linalg.norm(object_position[:2] - target))
                )

        if renderer is not None:
            frame_index = int(elapsed * FPS)
            if frame_index != last_frame_index:
                last_frame_index = frame_index
                camera = "inspection" if active_task is not None and phase in {
                    "TACTILE GRASP",
                    "PRECISION INSERT",
                    "RELEASE + VERIFY",
                } else "overview"
                renderer.update_scene(data, camera=camera)
                raw = renderer.render().copy()
                frames.append(
                    annotate_frame(
                        raw,
                        elapsed,
                        active_task,
                        phase,
                        measured_tactile,
                        current_force,
                        placement_errors,
                    )
                )

    final_positions = {
        task.body: data.xpos[object_id].round(5).tolist()
        for task, object_id in zip(TASKS, object_ids)
    }
    while len(placement_errors) < 2:
        idx = len(placement_errors)
        pos = np.asarray(final_positions[TASKS[idx].body])
        placement_errors.append(
            float(np.linalg.norm(pos[:2] - np.asarray(TASKS[idx].target)))
        )

    success = (
        all(engaged)
        and all(released)
        and all(error < 0.11 for error in placement_errors)
        and np.isfinite(data.qpos).all()
    )
    summary = {
        "project": "CoralGuard: Closed-Loop Reef Restoration",
        "success": bool(success),
        "current_scale": current_scale,
        "placements_completed": int(sum(error < 0.11 for error in placement_errors)),
        "placement_errors_m": [round(error, 5) for error in placement_errors],
        "peak_tactile_n": round(peak_tactile, 3),
        "peak_current_n": round(peak_current, 3),
        "max_tracking_error_m": round(max_tracking_error, 4),
        "weld_engaged_from_contact_pose": engaged,
        "weld_released": released,
        "phase_count": len(phase_seen),
        "final_positions": final_positions,
        "simulation_seconds": TOTAL_S,
        "physics_steps": total_steps,
        "controller": {
            "type": "sensor-feedback finite-state machine",
            "position_feedback": True,
            "tactile_force_limiting": True,
            "disturbance_rejection": True,
            "qpos_teleportation": False,
        },
    }

    if renderer is not None:
        renderer.close()
        if video_path is None:
            raise ValueError("video_path is required when render_video=True")
        video_path.parent.mkdir(parents=True, exist_ok=True)
        iio.imwrite(video_path, np.asarray(frames), fps=FPS, codec="libx264", quality=7)
        summary["video"] = video_path.name
        summary["video_frames"] = len(frames)
    return summary


def run_benchmark(trials: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    episodes = []
    for _ in range(trials):
        scale = float(rng.uniform(0.70, 1.30))
        episodes.append(run_episode(current_scale=scale, render_video=False))
    success_count = sum(bool(episode["success"]) for episode in episodes)
    all_errors = [
        error
        for episode in episodes
        for error in episode["placement_errors_m"]
    ]
    return {
        "trials": trials,
        "seed": seed,
        "successes": success_count,
        "success_rate": round(success_count / max(1, trials), 4),
        "mean_placement_error_m": round(float(np.mean(all_errors)), 5),
        "p95_placement_error_m": round(float(np.percentile(all_errors, 95)), 5),
        "max_placement_error_m": round(float(np.max(all_errors)), 5),
        "current_scale_range": [0.70, 1.30],
        "episodes": episodes,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the CoralGuard MuJoCo mission and robustness benchmark."
    )
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20260731)
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=540)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.trials < 1:
        raise SystemExit("--trials must be at least 1")

    showcase = run_episode(
        current_scale=1.0,
        render_video=not args.skip_video,
        video_path=args.video,
        width=args.width,
        height=args.height,
    )
    benchmark = run_benchmark(args.trials, args.seed)
    report = {
        "showcase": showcase,
        "robustness_benchmark": benchmark,
    }
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if showcase["success"] and benchmark["success_rate"] >= 0.90 else 2


if __name__ == "__main__":
    sys.exit(main())

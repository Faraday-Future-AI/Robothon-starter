from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

try:
    import imageio.v3 as iio
    import mujoco
except ImportError as exc:
    raise SystemExit(
        "Missing demo dependency. Install with:\n"
        "  python3 -m pip install -r requirements.txt\n\n"
        f"Original error: {exc}"
    ) from exc


ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL = ROOT / "assets" / "Master" / "scene.xml"
DEFAULT_OUTPUT = ROOT / "outputs" / "cpt_flip_demo.mp4"
DEFAULT_TRAJECTORY = ROOT / "outputs" / "cpt_flip_trajectory.json"


BASE_JOINT_POSE = {
    "left_hip_pitch_joint": -0.18,
    "left_hip_roll_joint": 0.08,
    "left_hip_yaw_joint": 0.0,
    "left_knee_joint": 0.42,
    "left_ankle_pitch_joint": -0.22,
    "left_ankle_roll_joint": 0.0,
    "right_hip_pitch_joint": -0.18,
    "right_hip_roll_joint": -0.08,
    "right_hip_yaw_joint": 0.0,
    "right_knee_joint": 0.42,
    "right_ankle_pitch_joint": -0.22,
    "right_ankle_roll_joint": 0.0,
    "waist_yaw_joint": 0.0,
    "waist_pitch_joint": 0.03,
    "waist_roll_joint": 0.0,
    "left_shoulder_pitch_joint": 0.2,
    "left_shoulder_roll_joint": 0.5,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": -0.75,
    "left_wrist_yaw_joint": 0.0,
    "left_wrist_pitch_joint": 0.0,
    "left_wrist_roll_joint": 0.0,
    "right_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.5,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": -0.75,
    "right_wrist_yaw_joint": 0.0,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_roll_joint": 0.0,
    "head_yaw_joint": 0.0,
    "head_pitch_joint": 0.0,
}


def smoothstep(edge0: float, edge1: float, value: float) -> float:
    if value <= edge0:
        return 0.0
    if value >= edge1:
        return 1.0
    x = (value - edge0) / (edge1 - edge0)
    return x * x * (3.0 - 2.0 * x)


def set_joint(model: mujoco.MjModel, data: mujoco.MjData, name: str, value: float) -> None:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if joint_id < 0:
        return

    qpos_addr = model.jnt_qposadr[joint_id]
    if model.jnt_limited[joint_id]:
        low, high = model.jnt_range[joint_id]
        value = float(np.clip(value, low, high))
    data.qpos[qpos_addr] = value


def apply_pose(model: mujoco.MjModel, data: mujoco.MjData, time_s: float, duration_s: float) -> None:
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0

    cycle_duration = 2.8
    cycle_time = time_s % cycle_duration

    if cycle_time < 0.4:
        phase = smoothstep(0.0, 0.4, cycle_time)
        data.qpos[0] = 0.0
        data.qpos[1] = 0.0
        data.qpos[2] = 0.68
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]

        pose = dict(BASE_JOINT_POSE)
        pose["left_shoulder_pitch_joint"] = -0.5 + phase * (-0.8)
        pose["right_shoulder_pitch_joint"] = -0.5 + phase * (-0.8)
        pose["left_elbow_joint"] = -0.2 + phase * (-0.3)
        pose["right_elbow_joint"] = -0.2 + phase * (-0.3)
        pose["waist_pitch_joint"] = 0.03 + phase * 0.4

        for joint_name, value in pose.items():
            set_joint(model, data, joint_name, value)

    elif cycle_time < 0.8:
        phase = smoothstep(0.4, 0.8, cycle_time)
        data.qpos[0] = 0.0
        data.qpos[1] = 0.0
        data.qpos[2] = 0.68 - phase * 0.25
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]

        pose = dict(BASE_JOINT_POSE)
        pose["left_shoulder_pitch_joint"] = -1.3
        pose["right_shoulder_pitch_joint"] = -1.3
        pose["left_elbow_joint"] = -0.5
        pose["right_elbow_joint"] = -0.5
        pose["waist_pitch_joint"] = 0.43 + phase * 0.6
        pose["left_knee_joint"] = 0.42 + phase * 0.5
        pose["right_knee_joint"] = 0.42 + phase * 0.5
        pose["left_hip_pitch_joint"] = -0.18 + phase * 0.3
        pose["right_hip_pitch_joint"] = -0.18 + phase * 0.3

        for joint_name, value in pose.items():
            set_joint(model, data, joint_name, value)

    elif cycle_time < 1.6:
        phase = smoothstep(0.8, 1.6, cycle_time)
        flip_angle = phase * 2.0 * math.pi

        data.qpos[0] = 0.0
        data.qpos[1] = 0.0
        data.qpos[2] = 0.43 + phase * 0.6

        half_angle = flip_angle / 2.0
        data.qpos[3:7] = [math.cos(half_angle), math.sin(half_angle), 0.0, 0.0]

        pose = dict(BASE_JOINT_POSE)
        pose["left_shoulder_pitch_joint"] = -1.3
        pose["right_shoulder_pitch_joint"] = -1.3
        pose["left_elbow_joint"] = -0.5
        pose["right_elbow_joint"] = -0.5
        pose["waist_pitch_joint"] = 1.03
        pose["left_knee_joint"] = 0.92 - phase * 0.7
        pose["right_knee_joint"] = 0.92 - phase * 0.7
        pose["left_hip_pitch_joint"] = 0.12 - phase * 0.2
        pose["right_hip_pitch_joint"] = 0.12 - phase * 0.2

        for joint_name, value in pose.items():
            set_joint(model, data, joint_name, value)

    elif cycle_time < 2.2:
        phase = smoothstep(1.6, 2.2, cycle_time)
        flip_angle = 2.0 * math.pi + phase * math.pi

        data.qpos[0] = 0.0
        data.qpos[1] = 0.0
        data.qpos[2] = 1.03 - phase * 0.5

        half_angle = flip_angle / 2.0
        data.qpos[3:7] = [math.cos(half_angle), math.sin(half_angle), 0.0, 0.0]

        pose = dict(BASE_JOINT_POSE)
        pose["left_shoulder_pitch_joint"] = -1.3 + phase * 1.5
        pose["right_shoulder_pitch_joint"] = -1.3 + phase * 1.5
        pose["left_elbow_joint"] = -0.5 + phase * 0.3
        pose["right_elbow_joint"] = -0.5 + phase * 0.3
        pose["waist_pitch_joint"] = 1.03 - phase * 0.8
        pose["left_knee_joint"] = 0.22 - phase * 0.3
        pose["right_knee_joint"] = 0.22 - phase * 0.3
        pose["left_hip_pitch_joint"] = -0.08 - phase * 0.2
        pose["right_hip_pitch_joint"] = -0.08 - phase * 0.2

        for joint_name, value in pose.items():
            set_joint(model, data, joint_name, value)

    else:
        phase = smoothstep(2.2, 2.8, cycle_time)
        data.qpos[0] = 0.0
        data.qpos[1] = 0.0
        data.qpos[2] = 0.53 - phase * 0.15
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]

        pose = dict(BASE_JOINT_POSE)
        pose["left_shoulder_pitch_joint"] = 0.2
        pose["right_shoulder_pitch_joint"] = 0.2
        pose["left_elbow_joint"] = -0.75
        pose["right_elbow_joint"] = -0.75
        pose["waist_pitch_joint"] = 0.23 - phase * 0.2
        pose["left_knee_joint"] = -0.08 + phase * 0.5
        pose["right_knee_joint"] = -0.08 + phase * 0.5
        pose["left_hip_pitch_joint"] = -0.28 + phase * 0.1
        pose["right_hip_pitch_joint"] = -0.28 + phase * 0.1

        for joint_name, value in pose.items():
            set_joint(model, data, joint_name, value)

    mujoco.mj_forward(model, data)


def body_position(model: mujoco.MjModel, data: mujoco.MjData, body_name: str) -> list[float]:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"Missing body in MJCF: {body_name}")
    return data.xpos[body_id].copy().round(5).tolist()


def update_follow_camera(model: mujoco.MjModel, data: mujoco.MjData, camera: mujoco.MjvCamera, time_s: float) -> None:
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    lookat = data.xpos[base_id].copy() if base_id >= 0 else np.array([0.0, 0.0, 0.5])
    lookat[2] = max(0.2, lookat[2])

    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = lookat

    camera.distance = 2.2
    camera.azimuth = 60.0
    camera.elevation = -10.0


def run_demo(
    *,
    model_path: Path,
    video_path: Path,
    trajectory_path: Path,
    duration_s: float,
    fps: int,
    width: int,
    height: int,
) -> dict:
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, width=min(width, 640), height=min(height, 480))
    camera = mujoco.MjvCamera()

    video_path.parent.mkdir(parents=True, exist_ok=True)
    trajectory_path.parent.mkdir(parents=True, exist_ok=True)

    frames: list[np.ndarray] = []
    trajectory: list[dict] = []
    total_frames = int(duration_s * fps)

    for frame_idx in range(total_frames):
        time_s = frame_idx / fps
        apply_pose(model, data, time_s, duration_s)
        update_follow_camera(model, data, camera, time_s)
        renderer.update_scene(data, camera=camera)
        frames.append(renderer.render().copy())

        if frame_idx % max(1, fps // 10) == 0:
            trajectory.append(
                {
                    "time_s": round(time_s, 3),
                    "pelvis_pos": body_position(model, data, "pelvis"),
                    "qpos_ori": data.qpos[3:7].round(4).tolist(),
                }
            )

    final_pos = body_position(model, data, "pelvis")
    summary = {
        "project": "CPT Robot Flip Demo",
        "task": "The FF Master humanoid performs a front flip (somersault) animation.",
        "model": str(model_path),
        "source": "FF Master model package (assets/Master)",
        "video": str(video_path),
        "trajectory": str(trajectory_path),
        "duration_s": duration_s,
        "fps": fps,
        "success": abs(final_pos[2] - 0.68) < 0.15,
        "final_pelvis_pos": final_pos,
        "trajectory_samples": trajectory,
    }

    try:
        iio.imwrite(video_path, np.asarray(frames), fps=fps, codec="libx264")
    except Exception as exc:
        fallback = video_path.with_suffix(".gif")
        iio.imwrite(fallback, np.asarray(frames), fps=fps)
        summary["video"] = str(fallback)
        summary["video_fallback_reason"] = str(exc)

    trajectory_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a MuJoCo demo video of a robot doing a front flip."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--trajectory", type=Path, default=DEFAULT_TRAJECTORY)
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = run_demo(
        model_path=args.model,
        video_path=args.output,
        trajectory_path=args.trajectory,
        duration_s=args.duration,
        fps=args.fps,
        width=args.width,
        height=args.height,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "trajectory_samples"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
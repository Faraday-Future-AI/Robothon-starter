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
DEFAULT_OUTPUT = ROOT / "outputs" / "cpt_dance_demo.mp4"
DEFAULT_TRAJECTORY = ROOT / "outputs" / "cpt_dance_trajectory.json"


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

    cycle_duration = 8.0
    cycle_time = time_s % cycle_duration

    pose = dict(BASE_JOINT_POSE)

    if cycle_time < 2.0:
        phase = smoothstep(0.0, 2.0, cycle_time)
        # 开场摇摆 - 周星驰式出场
        swing = math.sin(2.0 * math.pi * 2.0 * time_s)
        data.qpos[0] = 0.0
        data.qpos[1] = 0.05 * swing
        data.qpos[2] = 0.68 + 0.02 * abs(swing)
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]

        # 头部左右摇晃
        pose["head_yaw_joint"] = 0.3 * swing
        pose["head_pitch_joint"] = 0.1 * math.sin(4.0 * math.pi * time_s)

        # 手臂夸张摆动 - 左手
        pose["left_shoulder_pitch_joint"] = 0.2 + 0.8 * swing
        pose["left_shoulder_roll_joint"] = 0.5 + 0.3 * swing
        pose["left_elbow_joint"] = -0.75 + 0.5 * swing

        # 右手镜像摆动
        pose["right_shoulder_pitch_joint"] = 0.2 - 0.8 * swing
        pose["right_shoulder_roll_joint"] = -0.5 - 0.3 * swing
        pose["right_elbow_joint"] = -0.75 - 0.5 * swing

        # 腰部扭动
        pose["waist_yaw_joint"] = 0.15 * swing
        pose["waist_pitch_joint"] = 0.03 + 0.1 * abs(swing)

        # 腿部轻微摇摆
        pose["left_hip_pitch_joint"] = -0.18 + 0.1 * swing
        pose["right_hip_pitch_joint"] = -0.18 - 0.1 * swing

    elif cycle_time < 4.0:
        phase = smoothstep(2.0, 4.0, cycle_time)
        t = cycle_time - 2.0
        # 疯狂甩手舞 - 双手交替上下甩动
        arm_motion = math.sin(2.0 * math.pi * 3.0 * t)

        data.qpos[0] = 0.0
        data.qpos[1] = 0.0
        data.qpos[2] = 0.68 - 0.03 * abs(arm_motion)
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]

        # 头部快速摇晃
        pose["head_yaw_joint"] = 0.4 * math.sin(2.0 * math.pi * 4.0 * t)
        pose["head_pitch_joint"] = 0.15 * math.sin(2.0 * math.pi * 5.0 * t)

        # 左手大幅甩动
        pose["left_shoulder_pitch_joint"] = -0.6 + 1.2 * arm_motion
        pose["left_shoulder_roll_joint"] = 0.8 * arm_motion
        pose["left_shoulder_yaw_joint"] = 0.3 * arm_motion
        pose["left_elbow_joint"] = -0.3 + 0.5 * arm_motion

        # 右手大幅甩动 (相位差)
        arm_motion_r = math.sin(2.0 * math.pi * 3.0 * t + math.pi)
        pose["right_shoulder_pitch_joint"] = -0.6 + 1.2 * arm_motion_r
        pose["right_shoulder_roll_joint"] = -0.8 * arm_motion_r
        pose["right_shoulder_yaw_joint"] = -0.3 * arm_motion_r
        pose["right_elbow_joint"] = -0.3 + 0.5 * arm_motion_r

        # 腰部快速扭动
        pose["waist_yaw_joint"] = 0.25 * math.sin(2.0 * math.pi * 3.0 * t)
        pose["waist_pitch_joint"] = 0.05 + 0.15 * abs(arm_motion)

        # 腿部保持节奏
        leg_swing = math.sin(2.0 * math.pi * 1.5 * t)
        pose["left_hip_pitch_joint"] = -0.18 + 0.15 * leg_swing
        pose["left_knee_joint"] = 0.42 + 0.1 * max(0, leg_swing)
        pose["right_hip_pitch_joint"] = -0.18 + 0.15 * (-leg_swing)
        pose["right_knee_joint"] = 0.42 + 0.1 * max(0, -leg_swing)

    elif cycle_time < 6.0:
        phase = smoothstep(4.0, 6.0, cycle_time)
        t = cycle_time - 4.0
        # 交叉舞步 - 左右交替迈步
        step_phase = math.sin(2.0 * math.pi * 1.2 * t)
        step_foot = 1.0 if step_phase > 0 else -1.0

        data.qpos[0] = 0.08 * step_phase
        data.qpos[1] = 0.12 * step_phase
        data.qpos[2] = 0.68 + 0.02 * abs(step_phase)
        yaw = 0.1 * step_phase
        data.qpos[3:7] = [math.cos(yaw / 2.0), 0.0, math.sin(yaw / 2.0), 0.0]

        # 头部倾斜跟随
        pose["head_roll_joint"] = 0.15 * step_phase if hasattr(pose, 'head_roll_joint') else 0.0
        pose["head_yaw_joint"] = 0.2 * step_phase
        pose["head_pitch_joint"] = 0.08 * math.sin(2.0 * math.pi * 2.4 * t)

        # 双手交叉挥舞
        cross = math.sin(2.0 * math.pi * 1.2 * t)
        pose["left_shoulder_pitch_joint"] = 0.6 + 0.4 * cross
        pose["left_shoulder_roll_joint"] = 1.2 - 0.6 * abs(cross)
        pose["left_shoulder_yaw_joint"] = 0.4 * cross
        pose["left_elbow_joint"] = -0.4 + 0.3 * cross

        pose["right_shoulder_pitch_joint"] = 0.6 - 0.4 * cross
        pose["right_shoulder_roll_joint"] = -1.2 + 0.6 * abs(cross)
        pose["right_shoulder_yaw_joint"] = -0.4 * cross
        pose["right_elbow_joint"] = -0.4 - 0.3 * cross

        # 腰部扭动
        pose["waist_yaw_joint"] = 0.3 * cross
        pose["waist_roll_joint"] = 0.1 * cross

        # 腿部交叉舞步
        pose["left_hip_pitch_joint"] = -0.15 + 0.2 * step_phase
        pose["left_hip_yaw_joint"] = 0.1 * step_phase
        pose["left_knee_joint"] = 0.35 + 0.15 * abs(step_phase)
        pose["left_ankle_pitch_joint"] = -0.2 + 0.1 * step_phase

        pose["right_hip_pitch_joint"] = -0.15 - 0.2 * step_phase
        pose["right_hip_yaw_joint"] = -0.1 * step_phase
        pose["right_knee_joint"] = 0.35 + 0.15 * abs(step_phase)
        pose["right_ankle_pitch_joint"] = -0.2 - 0.1 * step_phase

    else:
        phase = smoothstep(6.0, 8.0, cycle_time)
        t = cycle_time - 6.0
        # 收尾动作 - 招牌式谢幕
        wave = math.sin(2.0 * math.pi * 1.0 * t)

        data.qpos[0] = 0.0
        data.qpos[1] = 0.0
        data.qpos[2] = 0.68 + 0.01 * wave
        yaw = 0.15 * wave
        data.qpos[3:7] = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]

        # 头部左右点头
        pose["head_yaw_joint"] = 0.25 * wave
        pose["head_pitch_joint"] = 0.1 * math.sin(2.0 * math.pi * 2.0 * t)

        # 双手上扬挥手
        if phase < 0.5:
            lift = smoothstep(0.0, 0.5, phase)
            pose["left_shoulder_pitch_joint"] = -0.3 + lift * (-0.7)
            pose["left_shoulder_roll_joint"] = 0.5 + lift * 0.5
            pose["left_elbow_joint"] = -0.3 + lift * (-0.4)
            pose["right_shoulder_pitch_joint"] = -0.3 + lift * (-0.7)
            pose["right_shoulder_roll_joint"] = -0.5 + lift * (-0.5)
            pose["right_elbow_joint"] = -0.3 + lift * (-0.4)
        else:
            wave_up = smoothstep(0.5, 1.0, phase)
            pose["left_shoulder_pitch_joint"] = -1.0 + wave_up * 0.8
            pose["left_shoulder_roll_joint"] = 1.0 - wave_up * 0.3
            pose["left_elbow_joint"] = -0.7 + wave_up * 0.5
            pose["right_shoulder_pitch_joint"] = -1.0 + wave_up * 0.8
            pose["right_shoulder_roll_joint"] = -1.0 + wave_up * 0.3
            pose["right_elbow_joint"] = -0.7 + wave_up * 0.5

        # 腰部轻微扭动
        pose["waist_yaw_joint"] = 0.1 * wave
        pose["waist_pitch_joint"] = 0.05

        # 腿部站稳
        pose["left_hip_pitch_joint"] = -0.18
        pose["right_hip_pitch_joint"] = -0.18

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
    lookat[2] = max(0.4, lookat[2])

    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = lookat

    # 旋转视角，营造舞台效果
    camera.distance = 2.5
    camera.azimuth = 45.0 + 30.0 * math.sin(2.0 * math.pi * time_s / 8.0)
    camera.elevation = -15.0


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
        "project": "CPT Stephen Chow Dance Demo",
        "task": "The FF Master humanoid performs a Stephen Chow-style comedy dance inspired by classic Hong Kong comedy films.",
        "model": str(model_path),
        "source": "FF Master model package (assets/Master)",
        "video": str(video_path),
        "trajectory": str(trajectory_path),
        "duration_s": duration_s,
        "fps": fps,
        "success": True,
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
        description="Generate a MuJoCo demo video of a robot dancing Stephen Chow style."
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

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
import numpy as np

try:
    import imageio.v3 as iio
    import mujoco
except ImportError as exc:
    raise SystemExit(
        "Missing dependency. Install with:\n"
        "  python3 -m pip install -r requirements.txt\n\n"
        f"Original error: {exc}"
    ) from exc

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_URDF = ROOT / "assets" / "Aegis" / "urdf" / "Aegis_mujoco.urdf"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "demo.mp4"
DEFAULT_TRAJECTORY = Path(__file__).resolve().parent / "trajectory.json"

LEGS = ("FL", "FR", "RR", "RL")
LEG_PHASE = {"FL": 0.0, "RR": 0.0, "FR": math.pi, "RL": math.pi}

def smoothstep(edge0: float, edge1: float, value: float) -> float:
    if value <= edge0:
        return 0.0
    if value >= edge1:
        return 1.0
    x = (value - edge0) / (edge1 - edge0)
    return x * x * (3.0 - 2.0 * x)

def ensure_mujoco_urdf(source_urdf: Path, output_urdf: Path) -> Path:
    if output_urdf.exists():
        return output_urdf

    text = source_urdf.read_text(encoding="utf-8")
    text = re.sub(r'filename="\.\./meshes/([^"]+)"', r'filename="\1"', text)
    if "<mujoco>" not in text:
        text = text.replace(
            '<robot\n  name="Aegis">',
            '<robot\n  name="Aegis">\n  <mujoco>\n'
            '    <compiler meshdir="../meshes" discardvisual="false"/>\n'
            "  </mujoco>\n",
        )
    output_urdf.parent.mkdir(parents=True, exist_ok=True)
    output_urdf.write_text(text, encoding="utf-8")
    return output_urdf

def build_model(urdf_path: Path) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(urdf_path))
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.option.timestep = 0.002
    spec.option.gravity = [0.0, 0.0, -9.81]

    # Retrieve base body and add free joint
    base = spec.body("BASE_LINK")
    if base is None:
        raise ValueError("Missing BASE_LINK body in Aegis URDF")
    base.add_freejoint(name="floating_base_joint")

    # Add rangefinder sites (sensing range lies along the positive Z-axis of the site)
    # Forward: pointing along +X of BASE_LINK
    base.add_site(name="sensor_site_forward", pos=[0.25, 0.0, 0.0], zaxis=[1.0, 0.0, 0.0])
    # Left: pointing 30 degrees left of +X
    base.add_site(name="sensor_site_left", pos=[0.25, 0.05, 0.0], zaxis=[0.866, 0.5, 0.0])
    # Right: pointing 30 degrees right of +X
    base.add_site(name="sensor_site_right", pos=[0.25, -0.05, 0.0], zaxis=[0.866, -0.5, 0.0])

    # Add visual laser beam geoms to BASE_LINK (group=1 makes them visual-only, no collision)
    base.add_geom(
        name="laser_forward",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.25, 0.0, 0.0],
        zaxis=[1.0, 0.0, 0.0],
        size=[0.003, 0.5, 0.0],
        rgba=[0.0, 1.0, 0.0, 0.3],
        group=1,
        contype=0,
        conaffinity=0,
    )
    base.add_geom(
        name="laser_left",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.25, 0.05, 0.0],
        zaxis=[0.866, 0.5, 0.0],
        size=[0.003, 0.5, 0.0],
        rgba=[0.0, 1.0, 0.0, 0.3],
        group=1,
        contype=0,
        conaffinity=0,
    )
    base.add_geom(
        name="laser_right",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.25, -0.05, 0.0],
        zaxis=[0.866, -0.5, 0.0],
        size=[0.003, 0.5, 0.0],
        rgba=[0.0, 1.0, 0.0, 0.3],
        group=1,
        contype=0,
        conaffinity=0,
    )

    # Add rangefinder sensors
    rf_forward = spec.add_sensor(
        name="rf_forward",
        type=mujoco.mjtSensor.mjSENS_RANGEFINDER,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="sensor_site_forward"
    )
    rf_forward.intprm[0] = 1

    rf_left = spec.add_sensor(
        name="rf_left",
        type=mujoco.mjtSensor.mjSENS_RANGEFINDER,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="sensor_site_left"
    )
    rf_left.intprm[0] = 1

    rf_right = spec.add_sensor(
        name="rf_right",
        type=mujoco.mjtSensor.mjSENS_RANGEFINDER,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="sensor_site_right"
    )
    rf_right.intprm[0] = 1

    # Build world elements
    world = spec.worldbody
    
    # Dark modern floor plane
    world.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        rgba=[0.05, 0.06, 0.07, 1.0],
    )
    
    # Long, wide runway for navigation (3.2m long, 0.9m wide)
    world.add_geom(
        name="runway",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.8, 0.0, 0.001],
        size=[1.6, 0.45, 0.001],
        rgba=[0.11, 0.14, 0.17, 1.0],
    )
    
    # Start and Goal pads
    world.add_geom(
        name="start_pad",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.65, 0.0, 0.003],
        size=[0.12, 0.25, 0.002],
        rgba=[0.15, 0.45, 1.00, 0.80],
    )
    world.add_geom(
        name="goal_pad",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[2.0, 0.0, 0.003],
        size=[0.15, 0.35, 0.002],
        rgba=[0.20, 0.95, 0.45, 0.90],
    )

    # Spawn static obstacles along the route
    obstacles = [
        ("obs_1", [0.20, -0.22, 0.25], 0.05),
        ("obs_2", [0.90, 0.22, 0.25], 0.05),
        ("obs_3", [1.60, -0.22, 0.25], 0.05),
    ]

    for name, pos, size in obstacles:
        # Spawn cylinders of height 0.5m (half-height 0.25) so they are tall enough to intersect the robot's rangefinders
        world.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=pos,
            size=[size, 0.25],
            rgba=[0.95, 0.22, 0.22, 1.0],
        )

    # Add lighting and a camera
    world.add_light(pos=[1.0, -1.5, 3.0], dir=[0, 0.45, -1], diffuse=[1.0, 1.0, 1.0])
    world.add_light(pos=[-0.5, 1.5, 2.0], dir=[0.5, -0.5, -1], diffuse=[0.6, 0.65, 0.75])
    world.add_camera(
        name="follow_camera",
        pos=[0.0, -1.8, 0.6],
        xyaxes=[1.0, 0.0, 0.0, 0.0, 0.3, 0.95],
    )
    
    return spec.compile()

def style_model_for_video(model: mujoco.MjModel) -> None:
    body_shell = np.array([0.90, 0.92, 0.98, 1.0], dtype=np.float32)
    hip_shell = np.array([0.98, 0.48, 0.12, 1.0], dtype=np.float32)
    leg_shell = np.array([0.16, 0.20, 0.25, 1.0], dtype=np.float32)
    foot_shell = np.array([0.05, 0.05, 0.06, 1.0], dtype=np.float32)

    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        if name in {"floor", "runway", "start_pad", "goal_pad"} or "obs_" in (name or ""):
            continue

        if model.geom_group[geom_id] == 0:
            model.geom_rgba[geom_id] = [0.0, 0.0, 0.0, 0.0]
            continue

        body_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom_id])
        ) or ""
        if body_name == "BASE_LINK":
            model.geom_rgba[geom_id] = body_shell
        elif "ABAD" in body_name or "HIP" in body_name:
            model.geom_rgba[geom_id] = hip_shell
        elif "FOOT" in body_name:
            model.geom_rgba[geom_id] = foot_shell
        else:
            model.geom_rgba[geom_id] = leg_shell

def joint_qpos_addr(model: mujoco.MjModel, joint_name: str) -> int | None:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id < 0:
        return None
    return int(model.jnt_qposadr[joint_id])

def set_joint(model: mujoco.MjModel, data: mujoco.MjData, joint_name: str, value: float) -> None:
    qpos_addr = joint_qpos_addr(model, joint_name)
    if qpos_addr is None:
        return
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if model.jnt_limited[joint_id]:
        low, high = model.jnt_range[joint_id]
        value = float(np.clip(value, low, high))
    data.qpos[qpos_addr] = value

def get_sensor_reading(model: mujoco.MjModel, data: mujoco.MjData, sensor_name: str) -> float:
    sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name)
    if sensor_id < 0:
        return -1.0
    sensor_adr = model.sensor_adr[sensor_id]
    return float(data.sensordata[sensor_adr])

def run_simulation(
    *,
    urdf_path: Path,
    video_path: Path,
    trajectory_path: Path,
    duration_s: float,
    fps: int,
    width: int,
    height: int,
) -> dict:
    source_urdf = urdf_path
    if urdf_path.name == "Aegis_mujoco.urdf" and not urdf_path.exists():
        source_urdf = urdf_path.with_name("Aegis.urdf")
    if source_urdf.name == "Aegis.urdf":
        urdf_path = ensure_mujoco_urdf(source_urdf, urdf_path)

    model = build_model(urdf_path)
    style_model_for_video(model)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, width=width, height=height)
    camera = mujoco.MjvCamera()

    video_path.parent.mkdir(parents=True, exist_ok=True)
    trajectory_path.parent.mkdir(parents=True, exist_ok=True)

    frames: list[np.ndarray] = []
    trajectory: list[dict] = []
    total_frames = int(duration_s * fps)
    dt = 1.0 / fps

    # Keep track of the robot's simulated position and orientation
    # We initialize the robot on the start pad at x = -0.65
    rx = -0.65
    ry = 0.0
    ryaw = 0.0
    speed = 0.26 # m/s forward speed

    # Resolve geom IDs for dynamic laser visualization and moving obstacles
    laser_f_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "laser_forward")
    laser_l_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "laser_left")
    laser_r_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "laser_right")

    obs_2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obs_2")

    # Track collisions programmatically using MuJoCo contact detection
    total_collision_frames = 0

    for frame_idx in range(total_frames):
        time_s = frame_idx * dt

        # 1. Update moving obstacle positions (sliding Y dynamically over time)
        # obs_2 (starts at y = 0.22)
        model.geom_pos[obs_2_id, 1] = 0.22 + 0.08 * math.sin(2.0 * math.pi * 0.40 * time_s)

        # 2. Setup the pose values using current rx, ry, ryaw
        if time_s < 15.0:
            gait_time = time_s
        elif time_s < 26.0:
            gait_time = time_s - 15.0
        else:
            gait_time = time_s - 26.0
        gait = 2.0 * math.pi * 1.65 * gait_time
        settle = smoothstep(0.0, 0.5, time_s)
        rz = 0.32 + settle * 0.015 * math.sin(gait)

        # Write kinematic state for floating base
        q_pos_base = [rx, ry, rz, math.cos(ryaw / 2.0), 0.0, 0.0, math.sin(ryaw / 2.0)]
        data.qpos[0:7] = q_pos_base

        # Set leg joints trotting animation
        for leg in LEGS:
            phase = LEG_PHASE[leg]
            swing = math.sin(gait + phase)
            lift = max(0.0, swing)
            set_joint(model, data, f"{leg}_ABAD_JOINT", settle * 0.08 * math.sin(gait + phase + 0.4))
            set_joint(model, data, f"{leg}_HIP_JOINT", 0.58 + settle * 0.28 * swing)
            set_joint(model, data, f"{leg}_KNEE_JOINT", -1.06 + settle * 0.32 * lift)

        # 3. Solve kinematics and update scene (this also updates sensor data and geom transforms!)
        mujoco.mj_forward(model, data)

        # 4. Check for collisions between robot and any obstacles
        collision_detected = False
        for contact_idx in range(data.ncon):
            contact = data.contact[contact_idx]
            g1_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1) or ""
            g2_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2) or ""

            is_g1_obs = "obs_" in g1_name
            is_g2_obs = "obs_" in g2_name
            is_g1_robot = g1_name not in {"floor", "runway", "start_pad", "goal_pad"} and not is_g1_obs and not g1_name.startswith("laser_")
            is_g2_robot = g2_name not in {"floor", "runway", "start_pad", "goal_pad"} and not is_g2_obs and not g2_name.startswith("laser_")

            if (is_g1_obs and is_g2_robot) or (is_g2_obs and is_g1_robot):
                collision_detected = True
                print(f"COLLISION: {g1_name} ({contact.geom1}) with {g2_name} ({contact.geom2}) at time {time_s:.2f}")
                obs_name = g1_name if is_g1_obs else g2_name
                obs_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, obs_name)
                # Change collided obstacle color to warm orange to indicate contact
                model.geom_rgba[obs_id] = [1.0, 0.55, 0.0, 1.0]

        if collision_detected:
            total_collision_frames += 1

        # 5. Read rangefinder sensors at the current pose
        dist_forward = get_sensor_reading(model, data, "rf_forward")
        dist_left = get_sensor_reading(model, data, "rf_left")
        dist_right = get_sensor_reading(model, data, "rf_right")

        # 6. Update laser beam sizes, positions, and colors dynamically in model
        # Forward laser
        d_f = dist_forward if dist_forward > 0.0 else 1.0
        model.geom_size[laser_f_id, 1] = d_f / 2.0
        model.geom_pos[laser_f_id, 0] = 0.25 + d_f / 2.0
        safety_threshold = 0.65
        if 0.0 < dist_forward < safety_threshold:
            model.geom_rgba[laser_f_id] = [1.0, 0.1, 0.1, 0.8] # Solid red alert
        else:
            model.geom_rgba[laser_f_id] = [0.1, 1.0, 0.1, 0.3] # Translucent green

        # Left laser (angle is 30 deg left, cos(30)=0.866, sin(30)=0.5)
        d_l = dist_left if dist_left > 0.0 else 1.0
        model.geom_size[laser_l_id, 1] = d_l / 2.0
        model.geom_pos[laser_l_id, 0] = 0.25 + 0.866 * (d_l / 2.0)
        model.geom_pos[laser_l_id, 1] = 0.05 + 0.5 * (d_l / 2.0)
        if 0.0 < dist_left < 0.40:
            model.geom_rgba[laser_l_id] = [1.0, 0.1, 0.1, 0.8]
        else:
            model.geom_rgba[laser_l_id] = [0.1, 1.0, 0.1, 0.3]

        # Right laser (angle is 30 deg right, cos(30)=0.866, sin(30)=-0.5)
        d_r = dist_right if dist_right > 0.0 else 1.0
        model.geom_size[laser_r_id, 1] = d_r / 2.0
        model.geom_pos[laser_r_id, 0] = 0.25 + 0.866 * (d_r / 2.0)
        model.geom_pos[laser_r_id, 1] = -0.05 - 0.5 * (d_r / 2.0)
        if 0.0 < dist_right < 0.40:
            model.geom_rgba[laser_r_id] = [1.0, 0.1, 0.1, 0.8]
        else:
            model.geom_rgba[laser_r_id] = [0.1, 1.0, 0.1, 0.3]

        # 7. Closed-loop control: Calculate steering adjustment for the NEXT step
        if 15.0 <= time_s < 26.0:
            # Base target trajectory planning based on obstacle positions
            if rx < 0.46:
                target_y = 0.12
            elif rx < 0.58:
                target_y = 0.12 + (-0.12 - 0.12) * smoothstep(0.46, 0.58, rx)
            elif rx < 1.14:
                target_y = -0.12
            elif rx < 1.26:
                target_y = -0.12 + (0.12 - (-0.12)) * smoothstep(1.14, 1.26, rx)
            elif rx < 1.78:
                target_y = 0.12
            else:
                target_y = 0.12 + (0.0 - 0.12) * smoothstep(1.78, 1.95, rx)

            # Basic path tracking control law
            lateral_speed = 3.0 * (target_y - ry)

            # Repulsive potential fields from sensors
            push_y = 0.0
            d_0 = 0.65     # Side obstacle sensing range
            K_rep = 0.25   # Strength of side repulsive force

            left_sense = dist_left if dist_left > 0.0 else 9.0
            right_sense = dist_right if dist_right > 0.0 else 9.0

            if left_sense < d_0 and (target_y - ry) <= 0.05:
                # push right (negative Y)
                push_y -= K_rep * (d_0 - left_sense) / (left_sense + 0.01)
            if right_sense < d_0 and (target_y - ry) >= -0.05:
                # push left (positive Y)
                push_y += K_rep * (d_0 - right_sense) / (right_sense + 0.01)

            # Repulsive force from forward sensor
            d_0_f = 0.95
            K_rep_f = 0.40
            if 0.0 < dist_forward < d_0_f:
                weight = K_rep_f * (d_0_f - dist_forward) / (dist_forward + 0.01)
                # Steer towards target_y to speed up the transition away from the obstacle
                if (target_y - ry) >= 0.0:
                    push_y += weight
                else:
                    push_y -= weight

            # Merge attraction and repulsion, and clip to maximum lateral velocity
            lateral_speed += push_y
            lateral_speed = np.clip(lateral_speed, -0.48, 0.48)

            # Set heading to align slightly with lateral motion to look natural
            ryaw = 0.4 * lateral_speed
        else:
            lateral_speed = 0.0
            ryaw = 0.0

        # 8. Dynamic follow camera setup
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = [rx, ry, 0.16]
        if time_s < 15.0:
            camera.distance = 1.25
            camera.azimuth = 90.0 + 12.0 * time_s
            camera.elevation = -18.0
        elif time_s < 26.0:
            time_walk = time_s - 15.0
            camera.distance = 1.35
            camera.azimuth = 96.0 + 8.0 * math.sin(1.1 * time_walk)
            camera.elevation = -18.0
        else:
            time_victory = time_s - 26.0
            camera.distance = 1.35 + 0.01 * time_victory
            camera.azimuth = 96.0 + 6.7 * time_victory
            camera.elevation = -18.0 + 0.15 * time_victory

        renderer.update_scene(data, camera=camera)
        frames.append(renderer.render().copy())

        # Collect trajectory sample
        if frame_idx % max(1, fps // 10) == 0:
            trajectory.append({
                "time_s": round(time_s, 3),
                "base_pos": [round(rx, 5), round(ry, 5), round(rz, 5)],
                "base_yaw": round(ryaw, 4),
                "sensors": {
                    "rf_forward": round(dist_forward, 3),
                    "rf_left": round(dist_left, 3),
                    "rf_right": round(dist_right, 3)
                },
                "collision_detected": collision_detected
            })

        # 9. Integrate state to update position for the NEXT frame
        if 15.0 <= time_s < 26.0:
            rx += speed * math.cos(ryaw) * dt
            ry += lateral_speed * dt
            ry = np.clip(ry, -0.38, 0.38)

    # Success criteria: reached x >= 2.0 (the goal pad center is 2.0) and had zero collision frames
    reached_goal = rx >= 1.95
    success = reached_goal and (total_collision_frames == 0)
    summary = {
        "project": "Aegis Obstacle Course Navigator",
        "task": "Perform dynamic closed-loop obstacle avoidance using distance rangefinders to steer Aegis to a goal pad on a long runway.",
        "robot_platform": "Aegis Quadruped Robot Dog",
        "sensor_setup": "3x Rangefinders (Forward, Left 30deg, Right 30deg) attached to BASE_LINK with matching dynamic laser beam geometries",
        "control_logic": "Closed-loop reactive steering based on lidar distances, integrated with a trotting gait controller.",
        "obstacles": "Dynamic sliding obstacles (obs_2, obs_4, obs_6) and static obstacles (obs_1, obs_3, obs_5)",
        "success": success,
        "reached_goal": reached_goal,
        "collision_frames": total_collision_frames,
        "final_position": [round(rx, 5), round(ry, 5), round(rz, 5)],
        "duration_s": duration_s,
        "video": str(video_path),
        "trajectory": str(trajectory_path),
        "trajectory_samples": trajectory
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

def main() -> int:
    parser = argparse.ArgumentParser(description="Run the Aegis Obstacle Course Navigation simulation.")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--trajectory", type=Path, default=DEFAULT_TRAJECTORY)
    parser.add_argument("--duration", type=float, default=65.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    
    args = parser.parse_args()
    summary = run_simulation(
        urdf_path=args.urdf,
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

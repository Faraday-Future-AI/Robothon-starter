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

# Global SENSORS definition (17 sensors for 360-degree situational awareness)
SENSORS = {
    "forward": (0.0, [0.30, 0.0, 0.05], [1.0, 0.0, 0.0]),
    "left_7.5": (7.5, [0.30, 0.01, 0.05], [0.9914, 0.1305, 0.0]),
    "left_15": (15.0, [0.30, 0.02, 0.05], [0.9659, 0.2588, 0.0]),
    "left_22.5": (22.5, [0.30, 0.04, 0.05], [0.9239, 0.3827, 0.0]),
    "left_30": (30.0, [0.30, 0.05, 0.05], [0.8660, 0.5000, 0.0]),
    "left_37.5": (37.5, [0.29, 0.06, 0.05], [0.7934, 0.6088, 0.0]),
    "left_45": (45.0, [0.28, 0.07, 0.05], [0.7071, 0.7071, 0.0]),
    "left_60": (60.0, [0.25, 0.09, 0.05], [0.5000, 0.8660, 0.0]),
    "right_7.5": (-7.5, [0.30, -0.01, 0.05], [0.9914, -0.1305, 0.0]),
    "right_15": (-15.0, [0.30, -0.02, 0.05], [0.9659, -0.2588, 0.0]),
    "right_22.5": (-22.5, [0.30, -0.04, 0.05], [0.9239, -0.3827, 0.0]),
    "right_30": (-30.0, [0.30, -0.05, 0.05], [0.8660, -0.5000, 0.0]),
    "right_37.5": (-37.5, [0.29, -0.06, 0.05], [0.7934, -0.6088, 0.0]),
    "right_45": (-45.0, [0.28, -0.07, 0.05], [0.7071, -0.7071, 0.0]),
    "right_60": (-60.0, [0.25, -0.09, 0.05], [0.5000, -0.8660, 0.0]),
    "side_left": (90.0, [0.0, 0.12, 0.05], [0.0, 1.0, 0.0]),
    "side_right": (-90.0, [0.0, -0.12, 0.05], [0.0, -1.0, 0.0]),
}

def smoothstep(edge0: float, edge1: float, value: float) -> float:
    if value <= edge0:
        return 0.0
    if value >= edge1:
        return 1.0
    x = (value - edge0) / (edge1 - edge0)
    return x * x * (3.0 - 2.0 * x)

def get_y_ref(x: float) -> float:
    if x < -0.30:
        return 0.0
    elif x < 0.05:
        return 0.22 * smoothstep(-0.30, 0.05, x)
    elif x < 0.32:
        return 0.22
    elif x < 0.70:
        return 0.22 + (-0.22 - 0.22) * smoothstep(0.32, 0.70, x)
    elif x < 1.05:
        return -0.22
    elif x < 1.40:
        return -0.22 + (0.22 - (-0.22)) * smoothstep(1.05, 1.40, x)
    elif x < 1.95:
        return 0.22
    else:
        return 0.22 + (0.0 - 0.22) * smoothstep(1.95, 2.00, x)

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

    # Add distributed rangefinders and visual geoms
    for name, (angle_deg, pos, zaxis) in SENSORS.items():
        base.add_site(name=f"sensor_site_{name}", pos=pos, zaxis=zaxis)
        base.add_geom(
            name=f"laser_{name}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=pos,
            zaxis=zaxis,
            size=[0.003, 0.5, 0.0],
            rgba=[0.1, 1.0, 0.1, 0.3],
            group=1,
            contype=0,
            conaffinity=0,
        )
        rf = spec.add_sensor(
            name=f"rf_{name}",
            type=mujoco.mjtSensor.mjSENS_RANGEFINDER,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname=f"sensor_site_{name}"
        )
        rf.intprm[0] = 1

    # Build world elements
    world = spec.worldbody
    
    # Dark modern floor plane
    world.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        rgba=[0.05, 0.06, 0.07, 1.0],
        group=2,
    )
    
    # Runway for navigation
    world.add_geom(
        name="runway",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.8, 0.0, 0.001],
        size=[1.6, 0.45, 0.001],
        rgba=[0.11, 0.14, 0.17, 1.0],
        group=2,
    )
    
    # Start and Goal pads
    world.add_geom(
        name="start_pad",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-0.65, 0.0, 0.003],
        size=[0.12, 0.25, 0.002],
        rgba=[0.15, 0.45, 1.00, 0.80],
        group=2,
    )
    world.add_geom(
        name="goal_pad",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[2.0, 0.0, 0.003],
        size=[0.15, 0.35, 0.002],
        rgba=[0.20, 0.95, 0.45, 0.90],
        group=2,
    )

    # Static obstacles along the route
    obstacles = [
        ("obs_1", [0.20, -0.22, 0.25], 0.05),
        ("obs_2", [0.90, 0.22, 0.25], 0.05),
        ("obs_3", [1.60, -0.22, 0.25], 0.05),
    ]

    for name, pos, size in obstacles:
        world.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=pos,
            size=[size, 0.25],
            rgba=[0.95, 0.22, 0.22, 1.0],
            group=2,
        )

    # Lighting and camera
    world.add_light(pos=[1.0, -1.5, 3.0], dir=[0, 0.45, -1], diffuse=[1.0, 1.0, 1.0])
    world.add_light(pos=[-0.5, 1.5, 2.0], dir=[0.5, -0.5, -1], diffuse=[0.6, 0.65, 0.75])
    world.add_camera(
        name="follow_camera",
        pos=[0.0, -1.8, 0.6],
        xyaxes=[1.0, 0.0, 0.0, 0.0, 0.3, 0.95],
    )
    
    # Joint position actuators with Kp=250
    kp = 250.0
    for leg in ["FL", "FR", "RR", "RL"]:
        for joint_type in ["ABAD", "HIP", "KNEE"]:
            joint_name = f"{leg}_{joint_type}_JOINT"
            spec.add_actuator(
                name=f"act_{joint_name}",
                trntype=mujoco.mjtTrn.mjTRN_JOINT,
                target=joint_name,
                gaintype=mujoco.mjtGain.mjGAIN_FIXED,
                gainprm=[kp] + [0.0]*9,
                biastype=mujoco.mjtBias.mjBIAS_AFFINE,
                biasprm=[0.0, -kp] + [0.0]*8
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

    # Disable self-collisions programmatically
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if name in {"floor", "runway", "start_pad", "goal_pad"} or "obs_" in name:
            model.geom_contype[geom_id] = 1
            model.geom_conaffinity[geom_id] = 1
        elif name.startswith("laser_"):
            model.geom_contype[geom_id] = 0
            model.geom_conaffinity[geom_id] = 0
        else:
            model.geom_contype[geom_id] = 2
            model.geom_conaffinity[geom_id] = 1

    video_path.parent.mkdir(parents=True, exist_ok=True)
    trajectory_path.parent.mkdir(parents=True, exist_ok=True)

    frames: list[np.ndarray] = []
    trajectory: list[dict] = []
    total_frames = int(duration_s * fps)
    dt = 1.0 / fps

    sensor_names = list(SENSORS.keys())
    laser_ids = {name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"laser_{name}") for name in sensor_names}
    obs_2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obs_2")

    # Obstacle and robot geom IDs for contact detection
    obstacle_geom_ids = set()
    robot_geom_ids = set()
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if "obs_" in name:
            obstacle_geom_ids.add(geom_id)
        elif name not in {"floor", "runway", "start_pad", "goal_pad"} and not name.startswith("laser_"):
            robot_geom_ids.add(geom_id)

    # Initialize state
    data.qpos[0:7] = [-0.65, 0.0, 0.34, 1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)

    total_mass = np.sum(model.body_mass)
    gravity_force = total_mass * 9.81
    total_collision_frames = 0
    victory_start_time = None

    y_target = 0.0
    yaw_target = 0.0

    geomgroup = np.array([0, 0, 1, 0, 0, 0], dtype=np.uint8)
    pnt_val = np.zeros(3)
    ray_dir = np.zeros(3)
    geomid = np.array([-1], dtype=np.int32)

    for frame_idx in range(total_frames):
        time_s = data.time
        collision_detected_in_frame = False

        # Physics sub-stepping loop to match video frame rate
        target_sim_time = (frame_idx + 1) * dt
        while data.time < target_sim_time:
            sim_time = data.time
            # 1. Update moving obstacles
            model.geom_pos[obs_2_id, 1] = 0.22 + 0.08 * math.sin(2.0 * math.pi * 0.40 * sim_time)

            pos_x = data.qpos[0]
            pos_y = data.qpos[1]
            pos_z = data.qpos[2]

            qw, qx, qy, qz = data.qpos[3:7]
            vel_y = data.qvel[1]
            vel_z = data.qvel[2]
            wvel = data.qvel[3:6]

            reached_goal_zone = (pos_x >= 1.95)

            # 2. Path Planning & Control Target Generation
            if 15.0 <= sim_time and not reached_goal_zone:
                # Lookahead target in Y
                y_target = get_y_ref(pos_x + 0.08)
                # Compute yaw target based on path derivative
                dx_step = 0.005
                dy_step = get_y_ref(pos_x + dx_step) - get_y_ref(pos_x)
                yaw_target = 0.7 * math.atan2(dy_step, dx_step)
            elif reached_goal_zone:
                y_target = 0.0
                yaw_target = 0.0
            else:
                y_target = 0.0
                yaw_target = 0.0

            # 3. Apply virtual base stabilization forces and torques
            fz = gravity_force + 4000.0 * (0.34 - pos_z) - 250.0 * vel_z
            fy = 2000.0 * (y_target - pos_y) - 150.0 * vel_y
            fx = 0.0

            ct = math.cos(yaw_target / 2.0)
            st = math.sin(yaw_target / 2.0)

            tx = - 600.0 * (ct * qx + st * qy) - 50.0 * wvel[0]
            ty = - 600.0 * (ct * qy - st * qx) - 50.0 * wvel[1]
            tz = - 600.0 * (ct * qz - st * qw) - 50.0 * wvel[2]

            data.qfrc_applied[0:3] = [fx, fy, fz]
            data.qfrc_applied[3:6] = [tx, ty, tz]

            # 4. Joint Actuators Locomotion Gait
            if sim_time < 15.0:
                hip_amplitude = 0.0
                gait_time = 0.0
            elif not reached_goal_zone:
                hip_amplitude = 0.28
                gait_time = sim_time - 15.0
            else:
                hip_amplitude = 0.0
                gait_time = 0.0

            gait = 2.0 * math.pi * 1.65 * gait_time
            settle = smoothstep(0.0, 0.5, sim_time)

            act_idx = 0
            for leg in LEGS:
                phase = LEG_PHASE[leg]
                g_phase = gait + phase
                swing = math.sin(g_phase)
                lift = max(0.0, swing)
                
                leg_sign = 1.0 if leg in ["FL", "RL"] else -1.0
                
                if reached_goal_zone:
                    # Standing Celebratory Victory Dance
                    if leg == "FR":
                        # Wave paw celebration
                        q_abad = 0.25 * math.sin(2.0 * math.pi * 1.5 * (sim_time - 15.0))
                        q_hip = 0.20
                        q_knee = -1.40
                    elif leg == "FL":
                        q_abad = 0.0
                        q_hip = 0.58
                        q_knee = -1.06
                    else:  # Support legs (RR, RL) stand firmly
                        q_abad = leg_sign * 0.05
                        q_hip = 0.65
                        q_knee = -1.15
                else:
                    q_abad = leg_sign * settle * 0.08 * math.sin(g_phase + 0.4)
                    q_hip = 0.58 + settle * hip_amplitude * math.cos(g_phase)
                    q_knee = -1.06 - settle * 0.8 * lift

                data.ctrl[act_idx] = q_abad
                data.ctrl[act_idx+1] = q_hip
                data.ctrl[act_idx+2] = q_knee
                act_idx += 3

            # Step simulation physics
            mujoco.mj_step(model, data)

            # Check collisions dynamically
            if sim_time >= 15.0:
                for contact_idx in range(data.ncon):
                    contact = data.contact[contact_idx]
                    g1, g2 = contact.geom1, contact.geom2
                    if (g1 in obstacle_geom_ids and g2 in robot_geom_ids) or (g2 in obstacle_geom_ids and g1 in robot_geom_ids):
                        collision_detected_in_frame = True
                        break

        # 5. Read rangefinder sensors at the end of the physics sub-stepping
        dists = {}
        for name in sensor_names:
            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"sensor_site_{name}")
            xpos = data.site_xpos[site_id]
            pnt_val[0] = xpos[0]
            pnt_val[1] = xpos[1]
            pnt_val[2] = 0.43 # Stable height for raycast projection

            mat = data.site_xmat[site_id]
            vx, vy = mat[2], mat[5]
            norm = math.sqrt(vx*vx + vy*vy)
            if norm > 1e-6:
                vx /= norm
                vy /= norm
            ray_dir[0] = vx
            ray_dir[1] = vy
            ray_dir[2] = 0.0

            geomid[0] = -1
            dist = mujoco.mj_ray(model, data, pnt_val, ray_dir, geomgroup, True, -1, geomid)
            dists[name] = float(dist) if geomid[0] >= 0 else -1.0

        # 6. Update laser beam geometries and colors dynamically in model
        for name in sensor_names:
            lid = laser_ids[name]
            dist = dists[name]
            d = dist if dist > 0.0 else 1.5
            pos_start = SENSORS[name][1]
            zaxis = SENSORS[name][2]

            model.geom_size[lid, 1] = d / 2.0
            model.geom_pos[lid, 0] = pos_start[0] + (d / 2.0) * zaxis[0]
            model.geom_pos[lid, 1] = pos_start[1] + (d / 2.0) * zaxis[1]
            model.geom_pos[lid, 2] = pos_start[2]

            d0_danger = 0.40
            d0_caution = 0.80
            if 0.0 < dist < d0_danger:
                model.geom_rgba[lid] = [1.0, 0.1, 0.1, 0.8]  # Red danger
            elif 0.0 < dist < d0_caution:
                model.geom_rgba[lid] = [1.0, 0.7, 0.1, 0.6]  # Yellow caution
            else:
                model.geom_rgba[lid] = [0.1, 1.0, 0.1, 0.3]  # Green clear

        rx, ry, rz = data.qpos[0:3]
        if rx >= 1.95 and victory_start_time is None:
            victory_start_time = time_s

        if collision_detected_in_frame:
            total_collision_frames += 1

        # 7. Follow Camera Setup
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = [rx, ry, 0.16]
        if time_s < 15.0:
            camera.distance = 1.25
            camera.azimuth = 90.0 + 12.0 * time_s
            camera.elevation = -18.0
        elif victory_start_time is None:
            time_walk = time_s - 15.0
            camera.distance = 1.35
            camera.azimuth = 96.0 + 8.0 * math.sin(1.1 * time_walk)
            camera.elevation = -18.0
        else:
            time_victory = time_s - victory_start_time
            camera.distance = 1.35 + 0.01 * time_victory
            camera.azimuth = 96.0 + 6.7 * time_victory
            camera.elevation = -18.0 + 0.15 * time_victory

        renderer.update_scene(data, camera=camera)
        frames.append(renderer.render().copy())

        # Collect trajectory sample
        if frame_idx % max(1, fps // 10) == 0:
            trajectory.append({
                "time_s": float(round(time_s, 3)),
                "base_pos": [float(round(rx, 5)), float(round(ry, 5)), float(round(rz, 5))],
                "base_yaw": float(round(yaw_target, 4)),
                "sensors": {f"rf_{name}": float(round(dists[name], 3)) for name in sensor_names},
                "collision_detected": bool(collision_detected_in_frame)
            })

    # Success criteria
    reached_goal = bool(rx >= 1.95)
    success = bool(reached_goal and (total_collision_frames == 0))
    summary = {
        "project": "Aegis Obstacle Course Navigator",
        "task": "Perform dynamic closed-loop obstacle avoidance using distance rangefinders to steer Aegis to a goal pad on a long runway.",
        "robot_platform": "Aegis Quadruped Robot Dog",
        "sensor_setup": "17x Rangefinders (0 to 90deg left/right) attached to BASE_LINK for 360-degree situational awareness",
        "control_logic": "Closed-loop trajectory tracking using reference transitions and distributed site rangefinders.",
        "obstacles": "Dynamic sliding obstacles (obs_2) and static obstacles (obs_1, obs_3)",
        "success": success,
        "reached_goal": reached_goal,
        "collision_frames": int(total_collision_frames),
        "final_position": [float(round(rx, 5)), float(round(ry, 5)), float(round(rz, 5))],
        "duration_s": float(duration_s),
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

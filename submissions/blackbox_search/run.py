#!/usr/bin/env python3
"""
run.py - Black Box Search Simulation
"""

import json
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import imageio


SCENE_FILE = Path(__file__).parent / "scene_mountain.xml"

OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

TRAJECTORY_FILE = OUTPUT_DIR / "trajectory.json"
VIDEO_FILE = OUTPUT_DIR / "demo.mp4"

SIM_TIME_LIMIT = 120.0

ROBOT_SPEED = 0.15
TURN_SPEED = 0.15
SPIRAL_INCREMENT = 0.008
SPIRAL_ANGLE_SPEED = 0.1

VISION_RADIUS = 15.0
VISION_FOV_DEG = 180.0
FOUND_DISTANCE = 0.75

PATROL = 0
APPROACH = 1
FOUND = 2

TARGET_SPAWNS = [
    [-6.0, -5.5],
    [-5.0,  5.0],
    [-3.0,  6.5],
    [ 0.0, -6.0],
    [ 2.0,  5.5],
    [ 4.5,  4.5],
    [ 5.5, -4.0],
    [ 6.5,  1.5],
    [-6.5,  2.0],
]

SPIRAL_MAX_RADIUS = 20.0

VIDEO_FPS = 30
VIDEO_WIDTH = 640
VIDEO_HEIGHT = 480


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def normalize_angle(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def state_name(state):
    if state == PATROL:
        return "PATROL"
    if state == APPROACH:
        return "APPROACH"
    return "FOUND"


def main():
    print("=" * 60)
    print("BLACK BOX SEARCH")
    print("=" * 60)
    print(f"\nLoading model:\n{SCENE_FILE}\n")

    model = mujoco.MjModel.from_xml_path(str(SCENE_FILE))
    data = mujoco.MjData(model)

    dt = model.opt.timestep

    renderer = mujoco.Renderer(model, height=VIDEO_HEIGHT, width=VIDEO_WIDTH)

    target_pos = np.array(TARGET_SPAWNS[np.random.randint(len(TARGET_SPAWNS))])

    try:
        blackbox_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "blackbox")
        model.geom_pos[blackbox_id][0] = target_pos[0]
        model.geom_pos[blackbox_id][1] = target_pos[1]
    except Exception:
        pass

    robot_pos = np.array([-1.0, -1.0, 0.5])
    robot_yaw = 0.0
    state = PATROL

    spiral_radius = 0.0
    spiral_angle = 0.0

    trajectory = []
    frames = []
    sim_start = time.time()

    initial_distance = np.linalg.norm(target_pos - robot_pos[:2])

    print(f"Target Position : {target_pos}")
    print(f"Robot Start     : {robot_pos[:2]}")
    print(f"Initial Distance: {initial_distance:.2f}m")
    print("")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        last_print = 0
        frame_counter = 0

        while viewer.is_running():
            elapsed = time.time() - sim_start
            if elapsed > SIM_TIME_LIMIT:
                break

            direction_to_target = target_pos - robot_pos[:2]
            distance_to_target = np.linalg.norm(direction_to_target)
            target_angle = np.arctan2(direction_to_target[1], direction_to_target[0])
            angle_error = normalize_angle(target_angle - robot_yaw)

            visible = (
                distance_to_target <= VISION_RADIUS
                and abs(np.degrees(angle_error)) <= VISION_FOV_DEG / 2
            )

            if distance_to_target < 20.0 and state == PATROL:
                print(f"\nTarget in range ({distance_to_target:.2f}m) - approaching")
                state = APPROACH

            if state == PATROL and visible:
                state = APPROACH
                print("\nTarget detected")
                print(f"Distance: {distance_to_target:.2f}m")

            if distance_to_target < FOUND_DISTANCE:
                state = FOUND

            if state == PATROL:
                spiral_angle += SPIRAL_ANGLE_SPEED * dt
                spiral_radius += SPIRAL_INCREMENT * dt
                if spiral_radius > SPIRAL_MAX_RADIUS:
                    spiral_radius = 0.0

                waypoint_x = np.cos(spiral_angle) * spiral_radius
                waypoint_y = np.sin(spiral_angle) * spiral_radius
                waypoint = np.array([waypoint_x + 1.0, waypoint_y - 1.0])

                direction = waypoint - robot_pos[:2]
                dist_wp = np.linalg.norm(direction)

                if dist_wp > 0.3:
                    desired_yaw = np.arctan2(direction[1], direction[0])
                    yaw_error = normalize_angle(desired_yaw - robot_yaw)
                    robot_yaw += np.clip(yaw_error, -TURN_SPEED * dt, TURN_SPEED * dt)

                    robot_pos[0] += np.cos(robot_yaw) * ROBOT_SPEED * dt
                    robot_pos[1] += np.sin(robot_yaw) * ROBOT_SPEED * dt

                    for rock in [
                        np.array([-0.5, 2.0]),
                        np.array([1.0, 2.5]),
                        np.array([-3.0, -2.0]),
                        np.array([2.5, -2.0]),
                    ]:
                        d = np.linalg.norm(robot_pos[:2] - rock)
                        if d < 0.8:
                            robot_yaw += 0.3 * dt

            elif state == APPROACH:
                desired_yaw = target_angle
                yaw_error = normalize_angle(desired_yaw - robot_yaw)
                robot_yaw += np.clip(yaw_error, -TURN_SPEED * dt, TURN_SPEED * dt)

                robot_pos[0] += np.cos(robot_yaw) * ROBOT_SPEED * 1.5 * dt
                robot_pos[1] += np.sin(robot_yaw) * ROBOT_SPEED * 1.5 * dt

                for rock in [
                    np.array([-0.5, 2.0]),
                    np.array([1.0, 2.5]),
                    np.array([-3.0, -2.0]),
                    np.array([2.5, -2.0]),
                ]:
                    d = np.linalg.norm(robot_pos[:2] - rock)
                    if d < 0.8:
                        robot_yaw += 0.3 * dt

            if model.nq >= 7:
                data.qpos[0] = robot_pos[0]
                data.qpos[1] = robot_pos[1]
                data.qpos[2] = robot_pos[2]
                quat = np.array([
                    np.cos(robot_yaw / 2),
                    0.0,
                    0.0,
                    np.sin(robot_yaw / 2)
                ])
                data.qpos[3:7] = quat
                data.qvel[:] = 0

            mujoco.mj_forward(model, data)

            if frame_counter % 2 == 0:
                renderer.update_scene(data)
                img = renderer.render()
                frames.append(img)
            frame_counter += 1

            trajectory.append({
                "time": float(elapsed),
                "x": float(robot_pos[0]),
                "y": float(robot_pos[1]),
                "z": float(robot_pos[2]),
                "state": state_name(state),
                "distance_to_target": float(distance_to_target),
                "visible": bool(visible)
            })

            if elapsed - last_print > 1.0:
                print(
                    f"t={elapsed:.1f}s "
                    f"pos=({robot_pos[0]:.2f},{robot_pos[1]:.2f}) "
                    f"dist={distance_to_target:.2f} "
                    f"state={state_name(state)}"
                )
                last_print = elapsed

            if state == FOUND:
                print("\n" + "=" * 60)
                print("BLACK BOX FOUND!")
                print(f"Time     : {elapsed:.2f}s")
                print(f"Position : ({robot_pos[0]:.2f}, {robot_pos[1]:.2f})")
                print(f"Distance : {distance_to_target:.2f}m")
                print("=" * 60)

            viewer.sync()
            time.sleep(dt)

    if frames:
        print(f"\nSaving video ({len(frames)} frames)...")
        try:
            imageio.mimsave(str(VIDEO_FILE), frames, fps=VIDEO_FPS)
            print(f"Video saved: {VIDEO_FILE}")
        except Exception as e:
            print(f"Error saving video: {e}")
    else:
        print("No frames captured.")

    try:
        with open(TRAJECTORY_FILE, "w") as f:
            json.dump(trajectory, f, indent=2, cls=NumpyEncoder)
        print(f"\nTrajectory saved:\n{TRAJECTORY_FILE}")
    except Exception as e:
        print(f"\nError saving trajectory: {e}")
        with open(TRAJECTORY_FILE, "w") as f:
            f.write(str(trajectory))
        print("Saved as fallback text format.")


if __name__ == "__main__":
    main()
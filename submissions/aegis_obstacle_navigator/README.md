# Aegis Obstacle Course Navigator

This project implements a closed-loop obstacle avoidance simulation in MuJoCo using the Aegis quadruped robot dog platform.

## 📝 Project Overview

* **Robot Platform**: Aegis (Quadruped Robot Dog)
* **Task Goal**: Navigate a 3.0-meter-long runway with red spherical obstacles, steer around them in a closed-loop fashion, and reach the green goal pad at the end of the course.
* **Registration UUID**: `6f9adc4e-ceef-4874-8de9-21e44523b9a0`
* **Participant Username**: `mrnetwork0001`

---

## 🛠️ Technical Approach

### 1. Programmatic Model Compilation (`MjSpec`)
Instead of manually editing XML files, the simulation dynamically constructs the MuJoCo scene using python's `MjSpec` API:
* Loads the baseline robot URDF model.
* Attaches three custom **rangefinder** sites and sensors on `BASE_LINK`.
* Builds runway geometry, start pad, goal pad, and places obstacle geoms along the corridor.

### 2. Sensor Configuration
Three rangefinder sensors are mounted on the robot dog's base link pointing at different angles to simulate a basic lidar array:
* `rf_forward`: pointing directly forward (along the +X axis).
* `rf_left`: pointing 30 degrees left of forward.
* `rf_right`: pointing 30 degrees right of forward.

All sensors are compiled with `intprm[0] = 1` for proper ray-casting validation.

### 3. Closed-loop Steering Policy
At every timestep, the script reads `data.sensordata` to detect obstacles:
* **Detection & Override**: If the forward sensor detects an obstacle closer than 45cm, the controller overrides the default behavior and steers in the opposite direction of the closest side sensor (e.g. if the left sensor is closer, it steers right).
* **Side Correction**: If either side sensor detects an obstacle closer than 35cm, the robot steers away from that side.
* **Goal Alignment**: When no obstacles are detected, the robot computes a feedback steering velocity to align itself back to the center of the runway (`y = 0`) to reach the goal pad.

### 4. Locomotion Control
While steering is active, a trotting gait controller is kinematically computed and applied to the robot's leg joints (`FL`, `FR`, `RR`, `RL` ABAD, HIP, and KNEE joints) to simulate realistic quadruped locomotion.

---

## 🚀 How to Run

1. Make sure you have installed all requirements:
   ```bash
   python -m pip install -r requirements.txt
   ```

2. Run the navigation script:
   ```bash
   python submissions/aegis_obstacle_navigator/run_navigation.py
   ```

### Generated Outputs
* **Video**: `submissions/aegis_obstacle_navigator/demo.mp4` (a high-resolution camera-following showcase video of the run).
* **Trajectory Data**: `submissions/aegis_obstacle_navigator/trajectory.json` (contains positional history and sensor readings at each keyframe).

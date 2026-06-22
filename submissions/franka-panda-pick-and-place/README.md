# Franka Panda Pick-and-Place Controller

**V3 — Closed-Loop Force-Aware Robotic Manipulation**

A Franka Emika Panda 7-DOF robot arm with comprehensive pick-and-place capabilities, featuring **three layers of closed-loop control**: impedance control, visual servoing, and adaptive force regulation.

## Key Technical Innovations

### 1. True Closed-Loop Control (Rare)
- **Impedance Control**: Real-time Cartesian impedance with configurable K/B matrices
- **Adaptive Impedance**: Task-phase-dependent stiffness/damping (approach→grasp→lift→place)
- **Visual Servoing**: IBVS with image Jacobian for visual convergence
- **Slip Detection**: Force-rate-based slip monitoring during grasp

### 2. Force-Aware Manipulation
- **Force Estimation**: Contact force computation from MuJoCo sensors
- **Contact Classification**: Force-based state recognition (no_contact → light_touch → stable_grasp → firm_grasp)
- **Trajectory Recording**: Force data integrated into trajectory playback

### 3. Algorithmic Components
- **Forward/Inverse Kinematics**: Full 7-DOF analytical IK with multiple solutions
- **Redundancy Resolution**: Null-space optimization for joint limit avoidance
- **Obstacle Avoidance**: Potential field method with dynamic repulsion
- **Trajectory Generation**: Minimum-jerk, trapezoidal, and Bezier curves
- **Pose Interpolation**: SLERP + linear for smooth Cartesian paths
- **Grasp Planning**: Approach vector computation and pre-grasp positioning

## Architecture

```
franka_controller.py (1000+ lines)
├── Task 1-5:   FK, IK, Jacobian, Redundancy, Obstacle Avoidance
├── Task 6-10:  Trajectory, Grasp Planning, Gripper, Object Detection, Force Estimation
├── Task 11-15: Pick/Place, Force Control, Collision Detection, Trajectory Record
├── Task 16-20: Task Orchestration, Pose Interpolation, Impedance Control, Visual Servoing
├── Task 21-25: Skill Learning, Trajectory Record, Collision, Impedance, Visual Servoing
├── NEW:        Slip Detection, Adaptive Impedance, Contact Classifier
└── Helper:     render_frame, get_end_effector_pos, move_to_home, slerp_interpolation
```

## Test Coverage

85 test cases covering:
- Core algorithms (FK, IK, Jacobian)
- Closed-loop control (impedance, adaptive, visual servoing)
- Force sensing (estimation, slip detection, contact classification)
- Task execution (pick, place, orchestrate)
- Performance benchmarks (FK <0.5s/100, Jacobian <2s/100)

## Demo Video

The demo showcases:
1. System initialization and home positioning
2. Visual perception (object detection + pose estimation)
3. Trajectory planning (minimum-jerk with obstacle avoidance)
4. **Closed-loop pick** (impedance control + force monitoring)
5. **Slip detection** during transport
6. **Adaptive placement** (soft landing)
7. Multi-object stacking
8. High-speed sorting with force feedback

## Dependencies

- MuJoCo (mujoco>=3.0)
- NumPy
- Matplotlib (for video generation only)

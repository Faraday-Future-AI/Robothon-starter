# Franka Panda Pick-and-Place Controller

**V3 — Closed-Loop Force-Aware Robotic Manipulation**

## Demo Video (15s)

**Open-Loop vs Closed-Loop Comparison** — side-by-side demonstration showing:
- **Open-Loop**: Grasp fails → object drops (no force feedback)
- **Closed-Loop**: Grasp succeeds → slip detected → force compensated → object secured

Real-time force feedback curves, slip detection indicators, and adaptive impedance stiffness visualization.

## Key Technical Innovations

### Three-Layer Closed-Loop Control (Rare)
1. **Impedance Control**: Cartesian impedance with configurable K/B matrices
2. **Adaptive Impedance**: Task-phase-dependent stiffness (approach→grasp→lift→place)
3. **Visual Servoing**: IBVS with image Jacobian for visual convergence

### Force-Aware Manipulation
- **Slip Detection**: Force-rate monitoring during grasp — detects slip before object drops
- **Contact Classification**: Force-based state machine (no_contact → stable_grasp → firm_grasp)
- **Force Estimation**: Contact force computation from MuJoCo sensors

### Algorithmic Components
- Forward/Inverse Kinematics (7-DOF analytical IK)
- Redundancy Resolution (null-space optimization)
- Obstacle Avoidance (potential field method)
- Trajectory Generation (minimum-jerk, trapezoidal, Bezier)
- Pose Interpolation (SLERP + linear)
- Grasp Planning (approach vector + pre-grasp positioning)

## Test Coverage

85 test cases covering:
- Core algorithms (FK, IK, Jacobian)
- Closed-loop control (impedance, adaptive, visual servoing)
- Force sensing (estimation, slip detection, contact classification)
- Task execution (pick, place, orchestrate)
- Performance benchmarks

## Dependencies

- MuJoCo (mujoco>=3.0)
- NumPy
- Matplotlib

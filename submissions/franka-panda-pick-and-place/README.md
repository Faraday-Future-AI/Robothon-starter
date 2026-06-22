# Franka Panda Pick-and-Place Controller

**V3.2 — MuJoCo Real Physics Simulation**

## Demo Video (12s)

**Real MuJoCo physics simulation** — not matplotlib animation. Shows:
- Franka Panda 7-DOF arm in real physics
- Closed-loop grasp with force feedback
- Real-time contact force and grip force curves
- Phase progression: Approach → Descend → Grasp → Lift → Transport → Place

## Key Technical Innovations

### Three-Layer Closed-Loop Control
1. **Impedance Control**: Cartesian impedance with configurable K/B
2. **Adaptive Impedance**: Task-phase-dependent stiffness
3. **Visual Servoing**: IBVS with image Jacobian

### Force-Aware Manipulation
- **Slip Detection**: Force-rate monitoring during grasp
- **Contact Classification**: Force-based state machine
- **Force Estimation**: Contact force from MuJoCo sensors

### Algorithmic Components
- Forward/Inverse Kinematics (7-DOF)
- Redundancy Resolution (null-space optimization)
- Obstacle Avoidance (potential field)
- Trajectory Generation (minimum-jerk)
- Grasp Planning (approach vector + pre-grasp)

## Test Coverage

85 test cases:
- Core algorithms (FK, IK, Jacobian)
- Closed-loop control (impedance, adaptive, visual servoing)
- Force sensing (estimation, slip detection, contact classification)
- Task execution (pick, place, orchestrate)
- Performance benchmarks

## Dependencies

- MuJoCo (mujoco>=3.0)
- NumPy
- Matplotlib

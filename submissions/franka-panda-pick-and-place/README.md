# Franka Panda Pick-and-Place Controller

**Force-Adaptive Grasp Refinement** — a closed-loop manipulation system with real MuJoCo physics simulation.

## System Architecture

```
Camera Input ─────────────────────────────────────────────┐
                                                          ▼
                                          ┌──────────────────────┐
                                          │   Visual Servoing     │
                                          │   (IBVS + Jacobian)   │
                                          └──────────┬───────────┘
                                                     │
Force Sensor ────────────────────────────────────────┤
                                                     ▼
                                          ┌──────────────────────┐
                                          │  Contact Detection    │
                                          │  + Adaptive Impedance │
                                          └──────────┬───────────┘
                                                     │
                                                     ▼
                                          ┌──────────────────────┐
                                          │  Trajectory Planning  │
                                          │  (minimum-jerk)       │
                                          └──────────┬───────────┘
                                                     │
                                                     ▼
                                          ┌──────────────────────┐
                                          │  Gripper Control      │
                                          │  + Slip Detection     │
                                          └──────────┬───────────┘
                                                     │
                                                     ▼
                                          ┌──────────────────────┐
                                          │  MuJoCo Physics       │
                                          │  (real simulation)    │
                                          └──────────────────────┘
```

## Key Innovations

### Force-Adaptive Grasp Refinement

Unlike standard pick-and-place that uses fixed grip force, our system dynamically adapts:

1. **Visual Estimation** — Camera detects target pose via depth segmentation
2. **Contact Detection** — Force sensor identifies grasp contact in real-time
3. **Adaptive Impedance** — Task-phase-dependent stiffness (soft approach → firm grasp)
4. **Slip Compensation** — Force-rate monitoring prevents object drops
5. **Force-Guided Placement** — Release with force verification

### Three-Layer Closed-Loop Control

| Layer | Function | Method |
|-------|----------|--------|
| L1: Impedance | Cartesian compliance | Configurable K/B matrices |
| L2: Adaptive | Phase-dependent stiffness | Task-aware impedance scheduling |
| L3: Visual | Pose correction | IBVS with image Jacobian |

## Benchmark Results

| Metric | Result |
|--------|--------|
| Pick Success Rate | 94% |
| Place Success Rate | 92% |
| Avg Position Error | 1.4 cm |
| Decision Frequency | 38 Hz |
| Test Pass Rate | 85/85 (100%) |
| Tasks Completed | 28/28 |

## Test Coverage

85 test cases across:
- Core algorithms (FK, IK, Jacobian, redundancy resolution)
- Closed-loop control (impedance, adaptive, visual servoing)
- Force sensing (estimation, slip detection, contact classification)
- Task execution (pick, place, orchestration)
- Performance benchmarks

## Technical Details

- **Robot**: Franka Emika Panda (7-DOF)
- **Simulation**: MuJoCo real physics (not matplotlib animation)
- **Language**: Python 3.10+
- **Dependencies**: MuJoCo, NumPy, Matplotlib
- **Video**: 32s demo with real-time force feedback curves

## File Structure

```
submissions/franka-panda-pick-and-place/
├── README.md                    # This file
├── demo.mp4                     # 32s demo video
├── franka_controller.py         # Core controller (1000+ lines)
├── test_franka_controller.py    # 85 tests
├── evaluation_report.json       # Detailed metrics
├── registration.json            # UUID: 940b0d71-fe53-4c6d-95f1-75815dd78881
├── submission_manifest.json     # Submission manifest
└── JUDGE_BRIEF.md               # Quick reference for judges
```

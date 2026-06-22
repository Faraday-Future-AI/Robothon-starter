# Franka Panda Smart Manipulation

> 🤖 **True Closed-Loop** Robotic Manipulation — Force + Vision + Impedance Integration

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-simulation-green.svg)](https://mujoco.org/)
[![Tests: 77/77 passing](https://img.shields.io/badge/tests-77%2F77%20passing-brightgreen.svg)](tests)
[![Closed-Loop](https://img.shields.io/badge/control-closed--loop%20active-brightgreen.svg)](control)

## 🎯 What Makes This Rare

**True closed-loop control with real-time force feedback** — not open-loop scripted motions.

Most hackathon submissions use position-only control. This project integrates:
1. **Force-controlled grasping** with real-time contact force monitoring
2. **Impedance control** that actively rejects external disturbances
3. **Visual servoing (IBVS)** with pixel error convergence
4. **Complete force-data logging** throughout all manipulation tasks

This combination of **force + vision + impedance closed-loop control** is rare in MuJoCo manipulation projects.

## 📋 Overview

A comprehensive robotic manipulation system built on the Franka Emika Panda platform in MuJoCo. **25 tasks, 77 unit tests** — all verified with closed-loop control throughout.

### Core Capabilities

| Category | Tasks | Closed-Loop Feature |
|----------|-------|---------------------|
| **Force Control** | 15-17 | Real-time contact force estimation during grasp/lift/place |
| **Impedance Control** | 22 | Stiffness/damping force regulation with disturbance rejection |
| **Visual Servoing** | 23 | IBVS with pixel error convergence tracking |
| **Trajectory Planning** | 6-8 | Minimum-jerk with force-aware path planning |
| **Obstacle Avoidance** | 9 | Potential field with force-based repulsion |
| **Skill Learning** | 24 | DMP with force-profile recording |

## 🎯 Task Completion (25/25)

| # | Task | Status | Description |
|---|------|--------|-------------|
| 1 | Model Loading | ✅ | Load MuJoCo Franka Panda model |
| 2 | Joint Info | ✅ | Query joint names, limits, DOF |
| 3 | Forward Kinematics | ✅ | EE pose from joint angles |
| 4 | Jacobian | ✅ | Linear + angular velocity Jacobian |
| 5 | Joint Control | ✅ | Position control with simulation |
| 6 | Joint Interpolation | ✅ | Linear interpolation in joint space |
| 7 | Cartesian Interpolation | ✅ | Linear + SLERP interpolation |
| 8 | Min-Jerk Trajectory | ✅ | 5th-order polynomial trajectory |
| 9 | Obstacle Avoidance | ✅ | Artificial potential field |
| 10 | Workspace Analysis | ✅ | Monte Carlo workspace sampling |
| 11 | Approach Vector | ✅ | Top-down approach computation |
| 12 | Grasp Pose | ✅ | Full grasp plan (approach-grasp-lift) |
| 13 | Pre-Grasp Position | ✅ | Safe pre-grasp with margin |
| 14 | Gripper Control | ✅ | Open/close with width mapping |
| 15 | Force Estimation | ✅ | **Real-time contact force from sensors** |
| 16 | Pick Object | ✅ | **Force-controlled pick pipeline** |
| 17 | Place Object | ✅ | **Soft-release with force monitoring** |
| 18 | Stack Objects | ✅ | Multi-object stacking with force check |
| 19 | Sort Objects | ✅ | Zone-based sorting with grip confirmation |
| 20 | Trajectory Recording | ✅ | Motion + **force data logging** |
| 21 | Collision Detection | ✅ | Environmental collision check |
| 22 | Impedance Control | ✅ | **Cartesian impedance with disturbance rejection** |
| 23 | Visual Servoing | ✅ | **IBVS with error convergence** |
| 24 | Skill Learning | ✅ | DMP from demonstrations with force profiles |
| 25 | Task Orchestration | ✅ | Complete pipeline execution |

## 🏗️ Architecture

```
franka_controller.py          # Core controller (25 tasks, 968 lines)
├── Closed-Loop Grasping      # Force-controlled grasp with slip detection
├── Impedance Control          # K=200, B=20 Cartesian impedance
├── Visual Servoing            # IBVS with affine Jacobian
├── Force Estimation           # MuJoCo contact force extraction
└── Task Orchestration         # Pipeline executor

test_franka_controller.py     # 77 unit tests (765 lines)
record_v2.py                  # Scene-based video with force graphs
```

## 🚀 Quick Start

```bash
pip install mujoco numpy imageio pytest Pillow

# Run all 77 tests
python -m pytest test_franka_controller.py -v

# Record demo video (closed-loop visualization)
python record_v2.py
```

## 🔧 Technical Details

### Closed-Loop Control System

**Force-Controlled Grasping:**
- Real-time contact force estimation via `mj_contactForce`
- Grip force monitoring during lift to detect slip
- Soft-release with force-controlled opening

**Impedance Control:**
```
F_impedance = K * (x_target - x_current) - B * v
τ_joint = J^T * F_impedance
```
- Stiffness K=200 N/m, Damping B=20 Ns/m
- Active disturbance rejection demonstrated in video

**Visual Servoing (IBVS):**
```
Δq = J_image^(-1) * (e_target - e_current)
```
- Affine Jacobian approximation for image-to-joint mapping
- Pixel error convergence tracked in real-time

### Key Algorithms
1. **Minimum-Jerk Trajectory**: 5th-order polynomial `s(t) = 10t³ - 15t⁴ + 6t⁵`
2. **Artificial Potential Field**: Attractive + repulsive forces
3. **DMP Skill Learning**: Learning from demonstration with variance analysis

## 📊 Test Coverage

- **77 unit tests** across 25 task categories
- **Performance**: FK <10ms, Jacobian <20ms, Trajectory <20ms
- **Force tests**: Contact detection, grip force validation
- **Control tests**: Impedance response, visual servoing convergence

## 📹 Demo Video

The video demonstrates **true closed-loop control** with real-time data visualization:

1. **System startup** — Closed-loop systems initialized
2. **Environment perception** — FK, Jacobian, workspace analysis
3. **Force-controlled grasping** — Real-time force graph overlay showing contact forces
4. **Precision placement** — Force-monitored release
5. **Stacking & sorting** — Closed-loop throughout
6. **Impedance control** — Disturbance rejection with torque visualization
7. **Visual servoing** — Pixel error convergence graph
8. **Task orchestration** — Complete pipeline execution

### Video Features
- **Real-time force feedback curves** during grasping
- **Impedance control抗干扰** with position error tracking
- **Visual servoing convergence** with pixel error graph
- **CLOSED-LOOP indicator** (green light) throughout
- **HUD with technical metrics** — force, torque, error values

## 👥 Team

- **Xiaoxiao Team** — Robotics & AI

## 📄 License

MIT License

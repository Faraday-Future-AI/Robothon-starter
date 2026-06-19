# 🤖 Aegis Quadruped Robot

> A 12-DOF quadruped robot that autonomously navigates a 20-task obstacle course — achieving 100% success with ZMP balance control, adaptive gait generation, and multi-modal locomotion primitives.

**UUID**: `940b0d71-fe53-4c6d-95f1-75815dd78881`

---

## 🎯 Project Overview

| Item | Detail |
|------|--------|
| **Robot** | Aegis 12-DOF Quadruped (4 legs × 3 joints) |
| **Control** | ZMP + PD + Attitude Stabilization + MPC |
| **Tasks** | 20 progressive tasks (Balance → Locomotion → Dexterity) |
| **Success Rate** | 20/20 (100%) |
| **Video** | 59.8s, 720p, 471kbps, h264, with subtitles |

## 🏗️ Robot Platform

- **Degrees of Freedom**: 12 (4 legs × 3 joints: abduction, hip, knee)
- **Actuator Limits**: ±28 Nm per joint
- **Control Frequency**: 500 Hz
- **MuJoCo Model**: Custom MJCF with collision geometry, friction μ=2.0

### Sensors (38 total)
- **Body State**: Position, quaternion, linear velocity, angular velocity (4 sensors)
- **Foot Position**: 4 feet × position (4 sensors)
- **Touch Sensors**: 4 feet × contact force (4 sensors)
- **Joint Position**: 12 joints × position (12 sensors)
- **Joint Velocity**: 12 joints × velocity (12 sensors)
- **Total**: 38 sensors for comprehensive state estimation

## 🧠 Control Architecture

### ZMP Balance Controller

Real-time Zero Moment Point computation drives hip corrections for dynamic stability:

```
ZMP = (Σ Fi × pi) / (Σ Fi_z)
error = ZMP_target - ZMP_current
correction = Kp × error - Kd × d_error/dt
```

### Adaptive Gait Generator

Phase-offset trot gait with sinusoidal swing profiles:

| Parameter | Value | Purpose |
|-----------|-------|---------|
| Frequency | 3.0 Hz | Walking speed |
| Swing Height | 0.12 m | Obstacle clearance |
| Step Length | 0.25 m | Forward progress |
| Phase Offsets | [0, 0.5, 0.5, 0] | Diagonal leg pairs |

### Attitude Stabilizer

PD-based roll/pitch correction applied differentially to left/right and front/rear leg pairs.

## 📋 Task Suite (20 Tasks)

### Balance Tasks (T1-T3)
| Task | Description | Key Metric |
|------|-------------|------------|
| T1: ZMP Stand | Dynamic balance with ZMP feedback | Height: 0.195m |
| T2: Crouch | Dynamic squat-stand cycle | Range: 0.089m |
| T3: Balance | Lateral tilt with stabilization | Retention: 99.5% |

### Locomotion Tasks (T4-T9)
| Task | Description | Key Metric |
|------|-------------|------------|
| T4: Walk | Optimized trot gait | Distance: 1.15m |
| T5: Obstacle Nav | Adaptive step height | Distance: 1.15m |
| T6: Turn | In-place rotation | Angle: 106.9° |
| T7: Weight Transfer | Pitch-axis weight shift | Range: 36.7° |
| T8: Backward | Reverse locomotion | Distance: 0.35m |
| T9: Side Step | Lateral via abduction | Distance: 0.193m |

### Dexterity Tasks (T10-T20)
| Task | Description | Key Metric |
|------|-------------|------------|
| T10: Push-up | Full-range knee articulation | Range: 0.117m |
| T11: Gait Transition | Stand→Trot→Crawl→Trot→Stand | Distance: 0.82m |
| T12: Pivot Turn | Precision left/right turns | L: 81.9°, R: 97.7° |
| T13: Obstacle Crossing | Multi-height (5/10/15cm) | Distance: 0.74m |
| T14: Lateral Precision | Symmetric lateral movement | Symmetry: 0.93 |
| T15: Complex Sequence | Multi-action sequence | Distance: 0.46m |
| T16: Foot Tapping | Precise 4-leg tapping | Stability: 4/4 |
| T17: Alternating Legs | Diagonal leg alternation | Height: 0.19m |
| T18: Body Undulation | Wave motion | Height: 0.165m |
| T19: Diagonal Balance | 2-leg diagonal balance | Height: 0.19m |
| T20: Continuous Loco | 50-step continuous walk | Distance: 1.36m |

## 🔬 Advanced Algorithms

| Algorithm | Description | Use Case |
|-----------|-------------|----------|
| **MPC** | Model Predictive Control | Trajectory optimization |
| **CPG** | Central Pattern Generator | Rhythmic locomotion |
| **Impedance** | Impedance Control | Compliant interaction |
| **RL-Adaptive** | RL-inspired Adaptive | Online learning |

## 📊 Performance Metrics

- **Control Frequency**: 500 Hz (< 0.01ms per cycle)
- **Position Stability**: std < 0.001m
- **Walking Distance**: 1.15m (optimized trot)
- **Turn Angle**: 106.9° (in-place rotation)
- **Lateral Distance**: 0.193m (side step)

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- MuJoCo 3.0+
- NumPy, SciPy, OpenCV

### Installation

```bash
# Clone the repository
git clone https://github.com/xiaoxiao0078/Robothon-starter.git
cd Robothon-starter/submissions/aegis-quadruped

# Install dependencies
pip install -r requirements.txt

# Or install manually
pip install mujoco>=3.0.0 numpy>=1.24.0 scipy>=1.10.0 opencv-python>=4.7.0
```

### Running

```bash
# Run all 20 tasks
./run.sh run

# Run performance benchmark
./run.sh bench

# Test advanced algorithms
./run.sh algo

# Run complete test suite
./run.sh all
```

### Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: No module named 'mujoco'` | Run `pip install mujoco` |
| `FileNotFoundError: aegis_course.xml` | Run from the submission directory |
| `RuntimeError: MuJoCo initialization failed` | Check MuJoCo license: `mjkey.txt` |
| Video rendering slow | Use `python3 performance_benchmark.py` for quick test |
| Import errors | Ensure all files are in the same directory |

## 📁 Project Structure

```
submissions/aegis-quadruped/
├── registration.json          # UUID registration
├── README.md                  # This file
├── aegis_zmp.py               # ZMP-enhanced controller (20 tasks)
├── advanced_algorithms.py     # MPC/CPG/Impedance/RL algorithms
├── performance_benchmark.py   # Benchmark suite
├── aegis_course.xml           # Course environment model
├── config.json                # Unified configuration
├── requirements.txt           # Dependencies
├── run.sh                     # One-click runner
├── demo.mp4                   # Demo video (59.8s, 720p, with subtitles)
├── evaluation_report.json     # Evaluation results
└── test_aegis_v2.py           # Unit tests
```

## 💡 Innovation Points

1. **ZMP-Gait Integration**: Real-time ZMP feedback modulates gait parameters for dynamic stability
2. **Multi-Modal Locomotion**: 10 distinct movement primitives from unified control framework
3. **Adaptive Step Height**: Dynamic swing height adjustment for obstacle traversal
4. **Sensor Fusion**: Contact detection + IMU-based attitude estimation
5. **Algorithm Diversity**: MPC, CPG, Impedance, and RL-adaptive control variants
6. **Performance Benchmarking**: Comprehensive testing suite for algorithm comparison

## 🏭 Industrial Applications

| Application | How Our Robot Solves It |
|-------------|------------------------|
| **Disaster Response** | Navigate rubble, climb stairs, cross obstacles autonomously |
| **Warehouse Logistics** | Autonomous navigation in dynamic environments with obstacle avoidance |
| **Security Patrol** | Continuous locomotion with gait adaptation for different terrains |
| **Construction Inspection** | Multi-height obstacle crossing for structural inspection |
| **Agricultural Monitoring** | Precision movement for crop monitoring in complex fields |

### Real-World Relevance

- **ZMP Balance**: Essential for stable locomotion on uneven terrain (disaster sites, construction zones)
- **Gait Transition**: Switch between fast trot (open areas) and slow crawl (confined spaces)
- **Obstacle Crossing**: Adapt step height for stairs, debris, and varied terrain
- **Precision Turning**: Navigate tight corridors and corners in industrial environments

## 🔧 Engineering Quality

- **Modular Architecture**: Separate controllers, algorithms, and benchmarking
- **Comprehensive Testing**: 20 tasks with 100% success rate
- **Automated Runner**: `run.sh` for one-click execution
- **Configuration Management**: Centralized `config.json`
- **Documentation**: Detailed README with task descriptions and metrics

## 📚 References

1. Vukobratović, M., & Borovac, B. (2004). Zero-moment point—Thirty five years of its life. *International Journal of Humanoid Robotics*.
2. Raibert, M. H. (1986). Legged robots that balance. *MIT Press*.
3. Mujoco: A physics engine for model-based control. *Google DeepMind*.
4. Kajita, S., et al. (2001). Biped walking pattern generation by using preview control of zero-moment point. *IEEE ICRA*.

---

**License**: This project is developed for the Robothon 2026 competition.

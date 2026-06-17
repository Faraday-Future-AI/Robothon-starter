# Dexterous Triage Data Lab

A comprehensive MuJoCo-based dexterous hand data collection system for medical triage applications. Features 24-DOF hand performing five-finger grasping, cap rotation, and precise object manipulation.

## 🏆 Project Highlights

- **Five-Finger Coordinated Grasping**: Precision manipulation with tactile feedback
- **Medical Triage Task**: Vial grasping and cap rotation - robotic surgery level precision
- **Multi-Sensor Data Collection**: 30+ sensors including joint states, IMU, tactile, and contact forces
- **Advanced Control**: PID, impedance control, force control, and adaptive grasping
- **Data Augmentation**: Gaussian noise, time warping, amplitude scaling
- **Automated Demo Generation**: Video recording and visualization

## 🎯 Key Demonstrations

1. **Five-finger grasp and cap rotation**
2. **Adaptive grip force adjustment**
3. **Slip recovery during manipulation**
4. **Precision object placement**

## 📁 Project Structure

```
├── assets/
│   ├── robots/
│   │   └── dexhand.xml          # 24-DOF dexterous hand model
│   └── scenes/
│       ├── data_collection_arena.xml  # General collection scene
│       └── triage_arena.xml           # Medical triage scene
├── src/
│   ├── controller.py           # Core controllers (PID, Impedance, Teleop)
│   ├── triage_controller.py    # Triage-specific controllers
│   ├── data_collector.py       # Data collection and HDF5 storage
│   └── utils.py                # Utility functions
├── scripts/
│   ├── generate_demo.py        # Demo video generation
│   └── run_experiment.py       # Batch experiment runner
├── main.py                     # Main entry point
├── registration.json           # Competition registration
└── requirements.txt            # Dependencies
```

## 🚀 Quick Start

### Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Install MuJoCo (see Notes below)
# Download from: https://mujoco.org/
```

### Running Modes

```bash
# Teleoperation mode
python main.py --mode teleop --scene assets/scenes/triage_arena.xml

# Automated data collection
python main.py --mode collect --num_samples 100

# Generate demo video
python main.py --mode demo --duration 30

# Run triage task demonstration
python main.py --mode triage --scene assets/scenes/triage_arena.xml

# Visualize collected data
python main.py --mode visualize --input data/triage_demo_000.h5
```

## 🎮 Controls (Teleoperation Mode)

| Key | Action |
|-----|--------|
| `Space` | Close hand (increase grip) |
| `Shift` | Open hand (decrease grip) |
| `i` / `I` | Index finger flex / extend |
| `m` / `M` | Middle finger flex / extend |
| `r` / `R` | Ring finger flex / extend |
| `p` / `P` | Pinky finger flex / extend |
| `t` / `T` | Thumb flex / extend |
| `v` | Start/Stop recording |
| `R` | Reset simulation |

## 📊 Data Format

Collected data is stored in HDF5 format with the following structure:

```
/timestamps         # Time array
/joint_positions    # Joint position data
/joint_velocities   # Joint velocity data
/sensor_data        # Sensor readings (tactile, IMU, contact)
/actuator_forces    # Actuator torques
/system_energy      # Kinetic and potential energy
/metadata           # Task configuration and settings
```

## 🏥 Triage Task Scenarios

1. **Medical Vial Handling**: Grasp vial, rotate cap, place at target
2. **Pill Bottle Grasping**: Precise grip control for medication handling
3. **Syringe Manipulation**: Delicate object handling
4. **Tool Interaction**: Adaptive grasping for various tools

## 🛠️ Technical Stack

- **MuJoCo 3.x** - Physics simulation
- **Python 3.10+** - Core programming
- **NumPy** - Numerical computing
- **HDF5** - Data storage
- **Matplotlib** - Visualization
- **ImageIO** - Video generation

## 📝 Notes

1. **MuJoCo Installation**: Requires manual installation of MuJoCo binaries
   - Download from [mujoco.org](https://mujoco.org/)
   - Set `MUJOCO_PATH` environment variable
   - Follow official installation guide

2. **GPU Acceleration**: For best performance, ensure NVIDIA GPU with CUDA support

3. **Video Generation**: Demo mode requires `imageio-ffmpeg` for MP4 encoding

## 🎯 Applications

- **Medical Robotics Training Data**
- **Disaster Triage Assistance**
- **Accessibility Aids for Persons with Disabilities**
- **Robotic Pharmaceutical Handling**

---

**Project UUID**: 438a8329-a02c-4fdb-80b5-12bff9d9f69d  
**Team**: DataCollect_X  
**Category**: Data Collection
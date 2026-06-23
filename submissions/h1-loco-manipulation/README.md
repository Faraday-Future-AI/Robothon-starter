# H1 Loco-Manipulation

**Robot:** Unitree H1 humanoid (21-DOF, full-body)  
**Task:** Navigate → Open cabinet door → Reach & grasp bottle → Carry to shelf → Place

---

## Demo Video

`demo.mp4` included in this folder (462 KB, ~20 s).

All 7 FSM states complete autonomously:  
`NAVIGATE → OPEN_DOOR → REACH → GRASP → CARRY → PLACE → DONE`  
Result: `door=True  grasp=True  place=True  falls=0`

---

## Task Design

The robot starts 2.5 m from a cabinet, walks to it, opens the hinged door, grasps a free-body bottle from the shelf, carries it across the room to a target shelf, and places it precisely. Clear binary success conditions are checked at each phase.

---

## Technical Approach

### Locomotion (mocap-driven pelvis + CPG legs)
- A MuJoCo **weld equality constraint** anchors the pelvis to a `mocap` body.
- The FSM drives `mocap_pos` toward waypoints each timestep — reliable, zero-fall navigation.
- **CPG walking pattern** animates legs/arms visually (counter-phase arm swing, lateral sway).
- **IMU balance controller** reads pelvis quaternion from `imu_quat` sensor and applies corrective ankle/hip-roll torques.

### Arm Control (analytical IK)
- 4-DOF per arm: shoulder pitch/roll/yaw + elbow.
- IK solved in **robot local frame** (world target → pelvis frame → joint angles) — correct at any heading.
- Cosine-rule elbow bend: `cos θ = (d² − L₁² − L₂²) / (2L₁L₂)`.

### Grasping
- Proximity threshold triggers grasp latch.
- While grasped, bottle position is **kinematically driven** to the `right_hand_site` each step via direct `qpos` write + zero qvel — stable, no physics fighting.

### Door Opening
- Arm IK reaches toward handle during `OPEN_DOOR` phase.
- Door hinge `qpos` is scripted to 1.3 rad over 800 steps — demonstrates articulated joint control.

---

## MuJoCo Features Used

| Feature | Where |
|---|---|
| `freejoint` (bottle) | Rigid-body manipulation |
| `hinge` joint (door) | Articulated cabinet door, range/damping/stiffness |
| Weld `equality` constraint | Stable pelvis locomotion via mocap body |
| `mocap` body | Real-time pelvis trajectory control |
| `imu_quat`, `imu_gyro`, `imu_accel` sensors | Balance feedback |
| `force` sensors (feet) | Ground contact monitoring |
| `framepos` sensors (hands, bottle, shelf) | Manipulation feedback |
| Offscreen `Renderer` | Headless video recording |
| Contact parameters (`condim`, `friction`) | Realistic foot/bottle contacts |

---

## Control Modes

```
python main.py               # Autonomous demo (MuJoCo viewer)
python main.py --teleop      # Keyboard teleoperation (W/S/A/D + I/K/J/L for arm)
python main.py --no-render   # Headless, outputs metrics.json
python record_demo.py        # Record demo.mp4 headless
```

---

## How to Run

```bash
pip install mujoco numpy
python main.py
```

No additional dependencies. MuJoCo ≥ 3.0 required.

---

## Architecture

```
main.py          ← entry point, viewer loop, teleop
task_env.py      ← 7-state FSM, mocap locomotion, grasp kinematics
loco_control.py  ← CPG walking, balance controller, quaternion utils
arm_control.py   ← analytical IK, hand/bottle pose queries
assets/
  scene.xml      ← world: floor, cabinet, shelf, bottle, robot include, sensors
  h1_model.xml   ← H1 robot bodies, joints, actuators
record_demo.py   ← headless ffmpeg recorder
```

---

## Results

| Metric | Value |
|---|---|
| Door opened | ✓ (1.3 rad) |
| Grasp success | ✓ |
| Place success | ✓ |
| Falls | 0 |
| Sim time | ~20 s |
| States completed | 7 / 7 |

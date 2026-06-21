# H1 Humanoid Loco-Manipulation — Robothon 2026

A full-size H1-style humanoid robot that **navigates a cluttered room, opens a cabinet door, retrieves a bottle, carries it across the room, and places it on a target shelf** — all coordinated with whole-body loco-manipulation.

---

## Demo

> Run `python main.py` to launch the scripted demo.  
> A 1–3 min demo video is included as `demo.mp4`.

---

## Task Motivation

Whole-body loco-manipulation — where a robot must simultaneously balance, walk, and use its arms — is the frontier problem in embodied AI. Most existing demos isolate locomotion from manipulation. This project demonstrates coordinated whole-body behavior:

- The **legs and torso** maintain dynamic balance throughout
- The **arms** execute reach, grasp, carry, and place in sequence
- An **IMU + foot pressure sensors** feed a balance controller in real time
- A **cabinet with a hinge joint** and a **free-floating bottle** create contact-rich manipulation challenges

This directly mirrors what Faraday Future's Futurist humanoid must do in real-world tasks.

---

## Scene Design

```
assets/
  scene.xml       ← Room, cabinet, shelf, bottle, obstacle layout
  h1_model.xml    ← H1 humanoid: 19 DOF, PD actuators, sensors
```

**Environment elements:**
| Object | MJCF feature |
|---|---|
| Floor | Textured plane, friction=0.8 |
| Cabinet | Composite box geometry + hinge-jointed door |
| Bottle | Free-body (`freejoint`), cylinder geometry, mass=0.35 kg |
| Shelf | Metal structure with target placement zone |
| Obstacles | 3 static boxes to force navigation paths |

**Robot (H1-style, 19 DOF):**
| Subsystem | DOF | Actuator gain |
|---|---|---|
| Torso yaw | 1 | kp=200 |
| Each leg | 6 (hip yaw/roll/pitch, knee, ankle pitch/roll) | kp=100–300 |
| Each arm | 4 (shoulder pitch/roll/yaw, elbow) | kp=40–80 |

**Sensors:**
- `imu_quat`, `imu_gyro`, `imu_accel` — pelvis IMU (framequat, frameangvel, framelinvel)
- `left_foot_force`, `right_foot_force` — foot contact forces
- `left_hand_pos`, `right_hand_pos` — wrist site positions
- `bottle_pos`, `shelf_target_pos` — task-relevant site positions

---

## Control Architecture

```
main.py
  └── TaskEnv (task_env.py)           ← FSM task logic
        ├── WalkingController          ← CPG sinusoidal gait (loco_control.py)
        ├── BalanceController          ← Ankle/hip IMU feedback (loco_control.py)
        └── Arm IK + reach/grasp       ← Analytical IK 4-DOF arm (arm_control.py)
```

### FSM States

```
NAVIGATE → OPEN_DOOR → REACH → GRASP → CARRY → PLACE → DONE
```

| State | Behavior |
|---|---|
| NAVIGATE | CPG walking toward cabinet; turns to face target |
| OPEN_DOOR | Stand still; right arm reaches for door handle; pushes to 1.3 rad |
| REACH | Extend right arm toward bottle using analytical IK |
| GRASP | Confirm proximity (< 6 cm) for 200 steps; attach bottle to hand |
| CARRY | CPG walk to shelf; arm in retracted carry pose |
| PLACE | Lower arm to shelf height; release bottle |

### Walking (CPG)

Sinusoidal central pattern generator:
- Left leg phase φ, right leg phase φ+π
- Hip pitch amplitude scales with commanded speed `vx`
- Lateral hip roll sway for CoM balance
- Arm swing counter-phase to legs

### Balance

Ankle strategy: `ankle_corr = -kp_pitch × pelvis_pitch`  
Hip strategy:   `hip_corr   = -kp_roll  × pelvis_roll`  
Applied on top of every locomotion target each timestep.

### Arm IK

Analytical 4-DOF inverse kinematics:
- Shoulder pitch = elevation angle in sagittal plane
- Shoulder yaw = azimuth in transverse plane
- Elbow angle from law of cosines: `cos θ = (d² − l₁² − l₂²) / (2l₁l₂)`
- All outputs clipped to joint range limits

---

## Metrics

Each trial records:
- **Door opened** — cabinet door angle > 70% of target
- **Grasp success** — hand within 6 cm of bottle for 200+ steps
- **Place success** — bottle within 15 cm of shelf target at release
- **Task time** — wall-clock seconds from reset to DONE
- **Fall count** — times pelvis drops below 0.55 m

Run 10 trials and save `metrics.json`:
```bash
python main.py --trials 10 --no-render
```

---

## Install & Run

```bash
# 1. Clone and enter project
git clone <your-fork-url>
cd robothon-h1

# 2. Install dependencies (Python ≥ 3.10)
pip install -r requirements.txt

# 3. Scripted demo (viewer opens automatically)
python main.py

# 4. Keyboard teleoperation
python main.py --teleop

# 5. Run 10 headless trials + metrics
python main.py --trials 10 --no-render
```

### Teleoperation Controls

| Key | Action |
|---|---|
| W / S | Walk forward / backward |
| A / D | Turn left / right |
| Q / E | Strafe left / right |
| I / K | Right shoulder pitch up / down |
| J / L | Right shoulder yaw left / right |
| R | Reset episode |
| ESC | Quit |

---

## Dependencies

```
mujoco>=3.1.0
numpy>=1.24.0
scipy>=1.10.0
```

No GPU required. Runs on any platform with a one-line pip install.

---

## Limitations & Future Work

- **Grasp**: Uses proximity weld (copy hand position to bottle joint). A real dexterous hand with fingers would enable proper contact grasping.
- **Walking**: CPG + balance correction works for moderate speeds but lacks trajectory optimization. MPC would give more robust locomotion over obstacles.
- **Door opening**: Arm pushes via IK target; no force feedback loop. A torque controller on the door handle would be more realistic.
- **Whole-body IK**: Arms and legs are controlled independently. A full-body IK solver (e.g., via MuJoCo's `mj_jacBody`) would enable true whole-body coordination for complex reach-while-walking scenarios.

---

## Project Structure

```
robothon-h1/
├── assets/
│   ├── scene.xml          # Full environment MJCF
│   └── h1_model.xml       # H1 humanoid robot MJCF (19 DOF)
├── loco_control.py        # CPG walking + balance controller
├── arm_control.py         # Arm IK + reach/grasp helpers
├── task_env.py            # FSM task environment + metrics
├── main.py                # Entry point: viewer, teleop, trials
├── registration.json      # Participant UUID
├── requirements.txt
└── README.md
```

---

*Built with Kiro (Claude Sonnet) for Robothon 2026.*

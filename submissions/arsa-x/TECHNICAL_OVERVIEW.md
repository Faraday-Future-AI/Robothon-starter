# ARSA-X: Agentic Robotic Surgery Assistant eXtended

## The Surgical Autonomy Layer

Robotic surgery today operates on a continuous teleoperation model: every wrist rotation, grip adjustment, and needle trajectory must be commanded in real time by a human surgeon. This tightly coupled control loop consumes cognitive bandwidth on low-level manipulation that should be spent on clinical decision-making, is acutely sensitive to communication latency, and prevents surgical expertise from scaling beyond a single surgeon-to-patient ratio.

ARSA-X introduces a structured abstraction layer between the surgeon and the robot. Instead of commanding joint angles, the surgeon provides procedural intent — and ARSA-X decomposes that intent into a sequence of autonomous, physics-aware manipulation skills executed by a 23-degree-of-freedom robot arm and dexterous hand in the MuJoCo physics engine.

---

## System Overview

```
Surgeon Intent → Agentic Planner → Skill Library → MuJoCo Simulation
                       ↓
              Perception Layer ← Physics Feedback
```

The system is built in three layers:

**🧭 Agentic Planning Layer** — Converts surgical goals into ordered skill sequences, monitors execution for failures (needle slip, excessive force, timeout), and replans dynamically when errors occur. The planner handles both pre-defined surgical workflows and dynamic goal decomposition.

**🛠️ Skill Library** — Eight atomic, parameterised, reusable manipulation skills that form the core robotics contribution. Each skill is a deterministic joint-space control policy with multi-phase execution, smooth interpolation, and coordinated arm-plus-hand motion.

**👁️ Perception Layer** — Reads real-time simulation state through 23 joint position sensors, contact force arrays, and body pose tracking to build an environmental model that informs planning and failure detection.

---

## Robotic Platform

The simulation combines two models from the MuJoCo Menagerie:

| Component | Description | Degrees of Freedom |
|-----------|-------------|-------------------|
| Franka Emika Panda | 7-DOF collaborative robot arm with position-controlled joints | 7 |
| Wonik Robotics Allegro Hand | 16-DOF dexterous hand with four multi-joint fingers (index, middle, ring, thumb) | 16 |
| **Combined total** | **23 controlled degrees of freedom** | **23** |

The two models are composed programmatically via MuJoCo 3.x's `MjSpec.attach()` API, which merges them into a single simulation model with the Allegro Hand mounted at the Panda's end-effector attachment site.

---

## Surgical Scene

The complete surgical environment is constructed programmatically through the MjSpec Python API — no XML editing required:

| Element | Implementation | Physics Feature |
|---------|---------------|-----------------|
| **Surgical table** | Box top with four cylindrical legs, positioned in world space | Fixed geoms, collision surface |
| **Deformable tissue** | Soft-contact box geom with MuJoCo's constraint solver controlled penetration (solref/solimp: 20ms time constant, 0.5 damping, wide impedance ramp) | Soft contact model allows needle indentation without the complexity or instability of particle-spring systems |
| **Surgical needle** | Capsule geom (6mm radius, 40mm length) with a free joint — 6-DOF motion in response to applied forces | Free joint, condim=6 contact, friction parameters |
| **Suture thread** | Visual-only capsule geoms attached to the needle (non-colliding) | Decorative, demonstrates scene composition |
| **Cameras** | Four fixed cameras with custom orientations: overhead, endoscopic close-up, side view, wide establishing | Fixed camera system with render-to-frame pipeline |
| **Lights** | Three directional lights: dome fill, surgical spotlight, side accent | Scene illumination for video rendering |

The tissue demonstrates MuJoCo's soft-contact solver: when the needle contacts the surface, the constraint solver allows controlled penetration that simulates tissue compliance.  A grid of non-colliding sphere particles on the surface provides visual reference for the deformation zone.

---

## 23-Channel Joint Sensor System

Every joint in the combined robot model is instrumented with a MuJoCo `JOINTPOS` sensor:

- 7 Panda arm sensors: `sensor_joint1` through `sensor_joint7`
- 16 Allegro hand sensors: `sensor_hand_ffj0` through `sensor_hand_thj3`

These sensors fill the `data.sensordata` array (shape 23×1) and provide the perception layer with direct joint-angle measurements for state estimation, contact force localization, and failure detection. The perception layer also reads contact forces from MuJoCo's contact solver array, enabling needle-grasp-force estimation and slip detection without additional sensor elements.

---

## Skill Library: Eight Atomic Surgical Skills

Each skill is a deterministic control policy implemented as a multi-phase joint-space interpolator. Skills are parameterised (different positions, angles, durations), reusable (can be composed in any order), and physics-aware (read live MuJoCo state, write joint targets that drive actuation through dynamics).

### 1. GraspNeedle (4 phases)
Approach the needle → open the Allegro Hand into a precision pinch pose → close index finger and thumb around the needle shaft → lift slightly to disengage from the surface. Coordinates all four fingers: index + thumb form the pinch, middle and ring curl out of the way.

### 2. OrientNeedle (1 phase)
Rotate the wrist (joint7) and forearm (joint5) to bring the needle to a 45° insertion angle while maintaining firm pinch grip. Demonstrates coordinated arm-hand motion under load.

### 3. StabilizeTissue (1 phase)
Apply gentle downward pressure near the intended puncture point to prevent tissue movement during needle insertion. Simulates the non-dominant hand's role in surgery.

### 4. InsertNeedle (3 phases)
Three-phase curved trajectory: approach the tissue surface (0-40%), drive the needle through with penetration (40-80%), exit and clear on the opposite side (80-100%). The Allegro Hand maintains maximum grip throughout to prevent needle loss during insertion.

### 5. PullSuture (1 phase)
Retract the arm along the approach vector while maintaining needle grip, drawing the suture thread through the puncture track. Demonstrates controlled retraction with constant force awareness.

### 6. RegraspNeedle (3 phases)
Recovery skill: release the needle → reposition the wrist → regrasp at a better pose. Used by the failure recovery system when the monitor detects needle slip.

### 7. TieKnot (3 phases)
Three-phase instrument tie: wrap the suture around the hand → pull the free end through the loop → tighten. Coordinates all four fingers in a specific sequence: index+thumb hold delicate control, middle+ring curl into a fist.

### 8. ReleaseObject (1 phase)
Open all fingers simultaneously to release the grasped object. Used at the end of procedures or before regrasping.

---

## Task Planning and Execution

The `SurgicalPlanner` maps high-level goals to skill sequences through keyword-driven decomposition:

**Input**: `"Place interrupted suture"` or `"suture"`  
**Output plan** (7 steps):
1. `stabilize_tissue` — gentle pressure near entry point
2. `grasp_needle` — approach, pinch, lift
3. `orient_needle` — rotate to 45°
4. `insert_needle` — drive through tissue
5. `pull_suture` — retract, drawing suture
6. `regrasp_needle` — release, reposition, regrasp
7. `tie_knot` — wrap, pull, tighten

**Input**: `"Place double interrupted suture"` or `"double"`  
**Output plan** (9 steps, two needle passes):
1. `stabilize_tissue` — gentle pressure near entry point
2. `grasp_needle` — approach, pinch, lift
3. `orient_needle` — rotate to 45°
4. `insert_needle` — drive through tissue
5. `pull_suture` — retract, drawing suture
6. `orient_needle` — rotate to 30° for second pass
7. `insert_needle` — second needle drive
8. `pull_suture` — second retraction
9. `tie_knot` — final knot

The `SkillExecutor` manages the complete skill lifecycle: initialization → per-timestep tick (interpolating joint targets) → completion. After each skill, the next is automatically advanced.

The planner supports keyword-driven goal mapping via `plan_from_goal()`: `"double"` / `"two"` → double suture workflow; `"suture"` / `"knot"` / `"interrupted"` → single suture workflow (default).

---

## Control Modes

**Teleoperation (Baseline)**: Direct keyboard control of the 7-DOF arm (individual joint selection with Q/E adjustment) and the 16-DOF hand (predefined open/close/pinch poses). Demonstrates the traditional continuous-control paradigm that ARSA-X upgrades.

**Agent-Assisted (Autonomous)**: The surgeon provides procedural intent, and the system handles decomposition, execution, monitoring, and recovery autonomously. The surgeon can observe progress through the simulation viewer and override at any time.

---

## Failure Detection and Recovery

The `FailureMonitor` continuously checks three failure modes during skill execution:

| Failure Mode | Detection Method | Recovery Action |
|-------------|-----------------|-----------------|
| **Needle slip** | Contact force on needle body drops below threshold for 3+ consecutive frames | Insert `RegraspNeedle` → retry current skill |
| **Excessive insertion force** | Contact force exceeds 5.0 threshold (indicates tissue damage risk) | Replan with adjusted parameters |
| **Skill timeout** | Skill exceeds 15-second maximum duration | Skip to next skill in plan |

When a failure is detected, the `SurgicalPlanner.replan()` method inserts recovery skills into the execution queue and advances the plan, giving the system autonomous recovery capability without surgeon intervention.

---

## Engineering Architecture

The codebase follows a strict modular architecture with clear separation of concerns:

```
src/
├── env/           # MuJoCo model composition, scene construction, tissue physics
├── perception/    # Sensor reading, pose tracking, force estimation
├── skills/        # Eight atomic surgical skills with shared base class
├── agent/         # Planner, executor, failure monitor
└── control/       # Teleoperation and autonomous control interfaces
```

Each layer has a defined API surface (importable classes with typed methods), enabling independent testing and future replacement of any component. The skill base class provides shared infrastructure (joint interpolation, state reading, smooth motion profiles) that all eight skills inherit from, eliminating code duplication.

The `SkillBase` provides:
- `set_joint()` / `set_joints()` — write joint targets to the simulation
- `lerp()` / `lerp_joints()` — smooth linear interpolation over skill duration
- `smoothstep()` — cubic Hermite easing for natural acceleration/deceleration profiles
- `body_pos()` / `_get_joint()` — read current state from the live simulation

---

## What Makes This System Distinct

1. **Abstraction over direct control**: The key architectural contribution is the intermediate skill layer that translates procedural intent into physics-aware robot actions. This is a structural robotics contribution, not an AI wrapper — the skills are deterministic control policies that operate on MuJoCo's physics, not learned models.

2. **23-DOF coordinated control**: The combined Panda + Allegro system demonstrates multi-joint coordination across a 7-DOF arm and 16-DOF hand simultaneously, with bimanual-like finger coordination (pinch, wrap, curl) happening in parallel with arm motion.

3. **Physics-grounded perception**: Rather than simulated sensor noise or ground-truth cheating, the perception layer reads the same MuJoCo data structures that enforce physics consistency — contact forces from the constraint solver, joint angles from the position sensors, body poses from the kinematic tree.

4. **Autonomous failure recovery**: The planning-execution-monitoring loop gives the system self-recovery capability without requiring surgeon intervention for common failure modes (slip, force overload, timeout).

5. **Reproducible deterministic simulation**: The entire system runs from a single entry point (`python run.py`) and produces deterministic outputs, enabling reproducible evaluation across different environments.

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Download robot models
python setup.py

# Interactive mode (keyboard teleoperation)
python run.py

# Autonomous interrupted suture demo
python run.py --mode autonomous

# Generate cinematic demo video (for evaluation)
python run.py --mode video --duration 120

# Collect sensor data (joint positions, wrist F/T, forces)
python run.py --mode data-collection --duration 60

# Headless autonomous mode (for CI)
python run.py --mode autonomous --headless
```

---

## ✅ Recent Improvements

### Camera Fix

All four scene cameras now use a `_camera_xyaxes()` helper that computes correct xyaxes vectors so each camera points directly at the surgical area. The video mode uses `time_s >= switch_time` transitions instead of the broken `abs()` window that caused black frames.

### Spring-Mesh Tissue

The original single box-geom with soft-contact has been replaced by a **5×4 spring-mass grid** of independent sphere bodies with free joints (6 DOF each). Adjacent spheres are linked by `mjEQ_CONNECT` equality constraints with compliance (solref=(0.02, 0.8)), creating a deformable spring mesh. Corner spheres are welded to the table via `mjEQ_WELD` anchors. Joint damping (0.03) prevents oscillation. The `DeformableTissue` class now tracks per-sphere displacements, max deformation, and contact force estimates.

### Wrist Force-Torque Sensor

A **6-axis force-torque sensor** at the Panda's `attachment` site (between arm and hand):
- `sensor_wrist_force` — 3-axis force (N) via `mjSENS_FORCE`
- `sensor_wrist_torque` — 3-axis torque (Nm) via `mjSENS_TORQUE`

Accessible via `SensorSuite.wrist_force()` / `SensorSuite.wrist_torque()` / `SensorSuite.raw_sensor()`.

### Data Collection Mode

`python run.py --mode data-collection` records 23 joint positions, wrist F/T, needle contact force, tissue displacement, and diagnostic frames to timestamped CSV/PNG/JSON under `outputs/data/`.

### Headless Flag

`python run.py --mode autonomous --headless` runs without a display viewer for headless CI environments.

### Latency Simulation

`python run.py --mode autonomous --latency-ms 200` simulates a 200 ms communication delay by buffering joint commands and applying them after the configured latency. This demonstrates a core Innovation claim: **why teleoperation fails under delay**. As latency increases (50–300 ms), the skill abstraction layer's autonomous control degrades gracefully where direct teleoperation would become unstable. The latency simulator works in all four modes (interactive, autonomous, video, data-collection) and logs the delay value to trajectory/data metadata.

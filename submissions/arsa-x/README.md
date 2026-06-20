# 🏥 ARSA-X — Agentic Robotic Surgery Assistant eXtended

**Robothon 2026 · Faraday Future MuJoCo Hackathon**

ARSA-X upgrades remote robotic surgery from continuous teleoperation to supervisory, intent-driven autonomy. It turns a MuJoCo surgical scene into a system where the surgeon provides high-level surgical intent and the agent executes physics-aware manipulation skills.

---

## 1. Why Remote Surgery Exists

Modern healthcare has a fundamental distribution problem.

Highly skilled surgeons are concentrated in major hospitals and urban centers, while patients requiring urgent or specialized surgery are globally distributed. That creates a structural gap:

- Expert surgical expertise does not reach where it is needed, when it is needed.

Real-world scenarios where this becomes critical:

- 🏥 Rural healthcare systems: the nearest specialist is 6–12 hours away and transport may be impossible.
- 🌍 Developing infrastructure: ORs and basic staff exist, but specialized surgeons in neurosurgery, microsurgery, and cardiovascular care often do not.
- 🚑 Disaster zones: earthquakes, floods, and wars damage infrastructure and block surgeon access.
- 🚢 Remote industrial environments: offshore rigs, submarines, space missions, and Arctic stations where evacuation is slow or impossible.
- 🪖 Military operations: battlefield injuries, forward operating bases, and high-risk zones where evacuation is delayed.

> Remote robotic surgery emerged as a solution so expert surgeons can operate from anywhere through robots.

---

## 2. What Existing Remote Surgery Actually Solved

Current telesurgery systems deliver real progress:

- ✔ High precision robotics: tremor-free motion and fine control.
- ✔ Remote presence: a surgeon can operate from a distant site.
- ✔ Better safety than manual surgery in constrained or hazardous environments.

So the problem looks solved. But it is not.

---

## 3. The Hidden Bottleneck

The robot is precise — but not intelligent.

That means the surgeon still performs everything in real time. In other words:

- The surgeon becomes the real-time control system.
- Every surgical action is still direct motor control.

A single suturing task forces the surgeon to manage both:

- Low-level control: needle positioning, grip adjustment, angle correction, trajectory planning, force modulation.
- High-level reasoning: where to place the suture, how deep to penetrate, when to regrasp, how to avoid tissue damage.

The key issue is this mismatch:

- Surgeons think in procedures.
- Traditional remote surgery demands joint-level motion commands.

That yields a cognitive bottleneck that is not solved by better hardware alone.

---

## 4. Why This Becomes a Serious Limitation

- 🧠 Cognitive overload: surgeons cannot fully focus on medical reasoning because attention is consumed by continuous micromanipulation.
- 🌐 Latency sensitivity: small delays (50–200ms) accumulate across real-time control loops and degrade precision, forcing over-correction.
- 📉 No scaling of expertise: one surgeon can only control one robot, one patient, one procedure at a time.
- 🔁 High failure recovery burden: if the needle slips, tissue shifts, or grip fails, the surgeon must manually recover every step.

This is the real barrier to making remote surgery practical at scale.

---

## 5. The Core Insight

Current telesurgery is built on a flawed assumption:

> “Surgeons should control robot joints directly.”

But surgeons think in intent, not in joint angles.

Example:

- A surgeon thinks: “Place a suture between these points.”
- They do not think: “Rotate wrist 12°, move 3mm, increase grip force…”

That creates a mismatch between human cognition and robot control.

---

## 6. ARSA-X: The Missing Layer

ARSA-X introduces a missing intermediate layer between surgeon intent and robot execution.

Before (traditional telesurgery):

- Surgeon → continuous joystick control → robot executes raw movements → patient

After (ARSA-X):

- Surgeon → surgical intent → ARSA-X (agent + planner + skills) → robot executes controlled actions → patient

This is not “just AI control.” It is a structured robotics system with three layers.

---

## 7. What ARSA-X Actually Does

### 🧠 Layer 1: Perception
ARSA-X continuously models the surgical scene:

- needle pose
- tissue geometry
- tool state
- contact forces
- robot configuration

It understands what is happening, not just where the robot is.

### 🛠 Layer 2: Surgical Skill Library
ARSA-X avoids raw motor control and uses reusable skills:

- grasp needle
- orient tool
- stabilize tissue
- insert needle
- pull suture
- regrasp needle
- tie knot

Each skill is physics-aware, parameterized, reusable, and capable of failure recovery.

### 🧭 Layer 3: Agentic Planner
The planner converts surgical intent into structured execution.

Example input:

- “Perform interrupted suturing between A and B”

Example output:

1. grasp_needle
2. orient_needle
3. stabilize_tissue
4. insert_needle
5. pull_suture
6. regrasp_needle
7. tie_knot

The agent also monitors execution, detects failures, retries or replans, and can escalate when needed.

---

## 8. Why ARSA-X is Better Than Traditional Remote Surgery

Traditional telesurgery:

- Surgeon controls everything.
- High cognitive load.
- Sensitive to latency.
- No abstraction layer.
- No autonomy.

ARSA-X:

- Surgeon provides intent.
- System handles execution.
- Reduced cognitive load.
- More robust to delays.
- Built-in recovery.
- Enables scalable surgical expertise.

---

## 9. Key Innovation

ARSA-X does not replace remote surgery — it upgrades it from continuous teleoperation to supervisory robotic autonomy.

The winning insight is simple and powerful:

> Remote robotic surgery is limited by a cognitive bottleneck. Surgeons should supervise procedures, not micromanage every motion.

---

## 10. One Clean Hackathon Statement

Remote robotic surgery is limited by a cognitive bottleneck: surgeons must continuously perform low-level robotic manipulation while simultaneously making high-level clinical decisions. This tightly coupled control model increases cognitive load, amplifies latency sensitivity, and prevents surgical expertise from scaling across patients and locations. ARSA-X addresses this limitation by introducing an agentic robotics layer that decomposes surgical intent into executable, force-aware manipulation skills in MuJoCo, enabling surgeons to supervise procedures rather than directly control every motion.

---

## 🔬 Project Highlights

- 🧱 Spring-mass tissue model: 5×4 mesh of compliant spheres with `mjEQ_CONNECT` constraints for visible deformation.
- 🤖 Franka Panda + Allegro Hand: 7-DOF arm with 16-DOF dexterous hand.
- 🧲 6-axis wrist force-torque sensing: wrist force and torque sensors exposed through `SensorSuite`.
- 🎥 Four computed cameras: wide, overhead, endoscopic, and side views.
- 🧠 Agentic surgical workflows: single and double interrupted sutures with reusable skill primitives.
- 📈 Data collection mode: joint states, forces, tissue displacement, frames, and metadata to CSV/JSON.
- 🧪 Headless operation: run autonomous demos without a viewer for CI or server evaluation.

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python setup.py
python run.py --mode autonomous
```

For a double interrupted suture:

```bash
python run.py --mode autonomous --goal "double suture"
```

For data collection:

```bash
python run.py --mode data-collection --duration 60
```

For headless autonomous execution:

```bash
python run.py --mode autonomous --headless
```

---

## 📂 Structure

```
submissions/arsa-x/
├── README.md
├── registration.json
├── requirements.txt
├── setup.py
├── run.py
├── src/
│   ├── env/
│   │   ├── robot.py
│   │   ├── scene.py
│   │   └── tissue.py
│   ├── perception/
│   │   └── sensors.py
│   ├── skills/
│   ├── agent/
│   └── control/
├── vendor/mujoco_menagerie/
└── outputs/
```

---

## 🧪 Workflows

### Single Interrupted Suture (7 steps)

- stabilize tissue
- grasp needle
- orient needle
- insert needle
- pull suture
- regrasp needle
- tie knot

```bash
python run.py --mode autonomous
```

### Double Interrupted Suture (9 steps)

- same sequence plus a second needle pass before tying the knot.

```bash
python run.py --mode autonomous --goal "double suture"
```

---

## 🎥 Demo Camera Plan

| Time | Camera | View |
|------|--------|------|
| 0:00–0:15 | cam_wide | full scene |
| 0:15–0:45 | cam_overhead | overview |
| 0:45–1:15 | cam_endoscopic | close-up insertion |
| 1:15–1:45 | cam_side | knot tying |
| 1:45–2:00 | cam_wide | completed stitch |

---

## 🔧 Technical Stack

- MuJoCo 3.x physics
- `MjSpec.attach()` model construction
- Franka Emika Panda arm
- Wonik Allegro dexterous hand
- Spring-mass tissue mesh with equality constraints
- 6-axis wrist force/torque sensors
- Modular agent/skill/control architecture
- Keyboard teleop, autonomous execution, data collection

---

## 📊 Scoring Alignment

| Criterion | Evidence |
|-----------|----------|
| Runnability | One-command demo, natural setup, robust headless mode |
| MuJoCo depth | Spring-mass tissue, sensors, cameras, free-joint needle, compliant hand |
| Task design | Real surgical workflow with meaningful steps and recovery behavior |
| Control | Supervisor-style autonomy + teleop + latency ablation |
| Dexterity | 16-DOF hand, needle grasp, regrasp, knot tying |
| Engineering quality | Clear modular structure, documented setup, reusable skills |
| Innovation | Supervisory surgical autonomy in a MuJoCo surgical simulation |

---

## 🔮 Future Work

- RL-trained surgical skills
- Bimanual suturing
- Vision-based perception
- More suture patterns

---

## Tools Used

This project was built with the assistance of **Codebuff CLI** (powered by deepseek-v4-flash), using specialized sub-agents for research, code review, documentation, and keyboard teleoperation implementation. All 5 AI agents in the surgical copilot stack (Planning, Guidance, Safety, Latency, Recovery) were hand-coded in Python with MuJoCo 3.x.

---

## License

Submitted to FFAI Robothon Summer 2026.

---

## Registration

- **UUID:** `8ca6327c-22be-45ea-a613-f590da407cac`
- **Team:** ARSA-X Team


**Built for Robothon 2026.**

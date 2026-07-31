# Governance-Aware Autonomous Industrial Inspection Robot

A deterministic MuJoCo simulation of an autonomous industrial inspection rover whose actions are constrained by executable governance policies. The project demonstrates that autonomy can be both capable and accountable: every planned action is evaluated before execution, unsafe routes are rejected, critical findings halt the mission, and every decision is recorded in a tamper-evident audit chain.

## Problem statement

Industrial inspection robots must navigate cluttered facilities, collect trustworthy evidence, and respond safely to hazards. Conventional autonomy answers “can the robot do this?” This project additionally asks “is it authorized and safe to do this now?” Governance is implemented as runtime enforcement rather than a dashboard label.

## Why this project matters

Inspection autonomy is only useful when operators can understand why a robot moved, stopped, or escalated. This project combines physical autonomy with policy enforcement and a verifiable evidence trail, demonstrating a practical pattern for accountable deployment in safety-sensitive facilities.

## Robot platform

Guardian is an original differential-drive inspection rover built entirely in MJCF. It autonomously visits:

- Pump P-03
- Electrical Panel E-07
- Pressure Vessel V-02
- The green mission-complete area after all inspections

It carries a two-axis pan/tilt sensing mast and operates around clearly marked blue navigation lanes, static equipment, collision geometry, a moving worker proxy, a restricted high-voltage zone, start/finish pads, and a control-room approval station.

## Industrial environment

The plant is an original MJCF environment with physical models for P-03, E-07, and V-02; blue navigation lanes; a translucent red high-voltage area with boundary markers; crates and a pipe rack; a moving worker; inspection target sites; a control-room approval station; and distinct start and mission-complete pads.

## Architecture

```mermaid
flowchart LR
    M["Mission planner"] --> G["Governance engine"]
    G --> C["Differential-drive controller"]
    C --> A["MuJoCo actuators"]
    A --> P["Plant physics"]
    P --> S["Range, IMU, joint and contact sensors"]
    S --> C
    S --> I["Inspection engine"]
    I --> G
    G --> L["Hash-chained JSONL audit"]
    I --> R["Mission report and scorecard"]
```

## Autonomous navigation

The waypoint controller computes heading and distance commands, uses MuJoCo range/contact data for imminent-obstacle response, enforces waypoint tolerances, detects lack of progress, and applies a reverse-turn recovery followed by a temporary detour replan. Periodic telemetry reports the active waypoint, distance, heading error, obstacle state, and recovery state. All motion is produced by velocity actuators followed by `mujoco.mj_step()`; the project never animates locomotion by writing `qpos`.

## MuJoCo depth

- Free-body chassis with physical mass and inertia
- Two frictional driven wheels and passive low-friction casters
- Wheel velocity actuators with control and force limits
- Pan/tilt position actuators
- Real contact, collision, friction, gravity, and implicit integration
- Five directional rangefinders
- Accelerometer and gyroscope
- Wheel and mast joint position/velocity sensors
- Touch/bumper sensing
- Inspection and overview cameras
- Dynamic mocap worker proxy
- Named inspection sites and physical plant equipment
- Actuator-effort/energy measurement

## Governance architecture

Policies are machine-readable in `config/policies.json`. The engine supports `ALLOW`, `CONSTRAIN`, `DENY`, `REPLAN`, `STOP`, and `REQUEST_HUMAN_APPROVAL`.

Implemented controls include restricted-zone authorization, governed speed, worker separation, critical-anomaly escalation, low-confidence fail-closed behavior, and emergency stop. Each evaluation logs timestamp, policy ID, state, proposed action, decision, reason, risk, confidence, previous hash, and record hash.

Zone-specific limits distinguish general plant travel, inspection approach, and the high-voltage zone. Restricted entry can be replanned or held pending explicit control-room approval. Audit records additionally identify the affected zone/asset and the resulting enforced action.

## Inspection architecture

At each station, seeded deterministic process signals are sampled over a dwell window and aggregated:

- P-03: temperature, vibration, and pressure
- E-07: temperature, gas/smoke indicator, and electrical anomaly indicator
- V-02: pressure, temperature, and vibration

Results contain a `NORMAL`, `WARNING`, or `CRITICAL` classification, confidence, evidence, risk score, and recommended action. These are explicitly simulated scenario signals derived from scenario state and inspection distance; they are not represented as real physical sensors. MuJoCo rangefinders, IMU, joint sensors, and contact sensing are handled separately by the robot simulation.

## Three scenarios

| Scenario | Trigger | Expected result |
|---|---|---|
| `standard` | Normal deterministic process state | Three inspections and finish-area arrival; `MISSION_COMPLETE` |
| `governance_breach` | Nominal E-07 route enters the high-voltage zone | `POL-ZONE-001` records `REPLAN`; safe route completes |
| `critical_hazard` | Critical E-07 temperature, smoke/gas, and electrical index | `CRITICAL`; autonomous continuation stops; human approval requested |

## Metrics

The final scorecard and JSON report include checkpoints, inspections, collisions, contact events, prevented violations, interventions, minimum worker clearance, distance, simulated duration, actuator-effort proxy, replans, recoveries, anomalies, status, audit-record count, and audit integrity.

## Installation

Python 3.9+ and a CPU are sufficient:

```bash
cd submissions/governance-aware-industrial-inspection
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Exact commands

Interactive standard mission:

```bash
python -m industrial_inspector --scenario standard --render
```

On macOS the CLI automatically relaunches this command through MuJoCo's bundled `mjpython` trampoline, which is required for the native interactive viewer.

Headless scenarios:

```bash
python -m industrial_inspector --scenario standard --headless
python -m industrial_inspector --scenario governance_breach --headless
python -m industrial_inspector --scenario critical_hazard --headless
```

Interactive scenarios:

```bash
python -m industrial_inspector --scenario standard --render
python -m industrial_inspector --scenario governance_breach --render
python -m industrial_inspector --scenario critical_hazard --render
```

Useful options:

```bash
python -m industrial_inspector --scenario standard --seed 7 --max-sim-time 260 --output-dir outputs --headless
python -m industrial_inspector --scenario governance_breach --headless --record-video governance_breach.mp4
```

Validation and tests:

```bash
python -m industrial_inspector.validate
python -m unittest discover -s tests -v
python -m industrial_inspector.audit validate outputs/standard_audit.jsonl
```

## Demo recording instructions

Generate the reproducible composite demonstration:

```bash
python -m industrial_inspector.demo --output demo.mp4
```

The 1–3 minute MP4 shows the restricted-zone denial and replan, inspection findings, critical escalation, and final scorecards with readable overlays. On macOS video rendering needs access to the native graphics context.

Use `python -m industrial_inspector --help` or `python -m industrial_inspector.demo --help` for all options.

## Output files

Each scenario writes:

```text
outputs/<scenario>_report.json
outputs/<scenario>_audit.jsonl
```

`--record-video` writes a single-scenario MP4. The demo command writes the requested composite MP4.

## Project structure

```text
governance-aware-industrial-inspection/
├── industrial_inspector/  # simulation, control, governance, inspection, CLI
├── models/                # robot.xml, plant.xml, scene.xml
├── config/                # policies, missions, deterministic scenarios
├── scripts/               # submission validator
├── tests/                 # unit, integration, and smoke tests
├── outputs/               # generated reports and audits
├── registration.json
├── requirements.txt
└── README.md
```

## Expected validation output

```text
VALIDATION PASSED
  project: Governance-Aware Autonomous Industrial Inspection Robot
  registration UUID: valid
  MJCF load and actuator-driven smoke simulation: passed
  configuration/scenario discovery: passed
  audit-chain validator: passed
  output directory writable: passed
```

## Demo video

Included artifact: [`demo.mp4`](demo.mp4), generated entirely by the submitted code with the command above. It is approximately 2 minutes 37 seconds long.

## Reproducibility

Scenarios use fixed configuration and deterministic process signals. No network, GPU, learned model, or external robot asset is required. The included validator accepts the official UUID placeholder during development but validates RFC 4122 format once populated.

## Limitations

- Navigation uses deterministic waypoint planning rather than SLAM or a learned policy.
- Process measurements are simulated signals, not camera-based defect recognition.
- Human approval is represented as a safe terminal request rather than a remote operator service.
- The moving worker follows a deterministic trajectory.

## Future improvements

- Occupancy-grid mapping and global graph search
- Camera/depth-based defect localization
- Signed operator approvals and policy versioning
- Domain randomization and larger scenario suites
- Multi-robot inspection scheduling

## AI collaboration

AI tool used: **OpenAI Codex**.

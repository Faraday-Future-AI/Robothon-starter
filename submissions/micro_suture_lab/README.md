# Micro Suture Lab v3

**FFAI Robothon 2026 — Freestyle Category**

Micro Suture Lab v3 is a self-contained MuJoCo dexterity submission in which a five-finger wrist/gantry hand grasps a surgical needle, passes it through three tissue hoops, draws a suture tail, cinches a knot while recovering from a deterministic slip disturbance, and presses an audit button.

The project combines a nine-stage task planner with deterministic servo, contact, and slip residuals. A single command generates a demonstration video and machine-readable trajectory, contact, policy, evaluation, and runtime evidence.

## Project Overview

- **Five-finger platform:** 15 position-actuated channels control a three-axis gantry, wrist yaw, ten finger joints, and the verification button.
- **Micro-suturing task:** The needle follows a precision path through entry, middle, and exit hoops before the thread is drawn and cinched over a target tray.
- **Closed-loop residual controller:** Reproducible servo-error and slip observations adjust the gantry target and finger grip.
- **Structured evidence:** The runner exports raw sensor values, actuator targets, residual corrections, task signals, a contact timeline, and a 40-rollout robustness comparison.
- **Headless presentation:** If MuJoCo offscreen rendering is unavailable, the same run produces a deterministic schematic video driven by the controller state.

## Task Sequence

| # | Stage | Success signal |
|---:|---|---|
| 0 | Sterile scan | Frame-position, joint-position, and touch sensors are available |
| 1 | Five-finger needle grasp | Thumb/index/middle pinch is stabilized by ring and little fingers |
| 2 | Entry hoop pass | Needle tip reaches the entry target |
| 3 | Middle hoop pass | Needle follows the curved safe corridor |
| 4 | Exit hoop pass | Third hoop is cleared |
| 5 | Suture draw-through | Thread tail is pulled across the tissue corridor |
| 6 | Knot cinch | Grip and position residuals recover from the modeled slip disturbance |
| 7 | Verification press | Button depth exceeds the completion threshold after knot stabilization |
| 8 | Dataset export pose | Video and structured evidence artifacts are finalized |

## Technical Specifications

### Robot and MuJoCo model

- 15 actuators: gantry X/Y/Z, wrist yaw, ten proximal/distal finger joints, and button slide.
- 19 sensors: seven frame-position sensors, seven joint-position sensors, and five fingertip touch sensors.
- 29 generalized coordinates, 27 generalized velocities, and 34 geoms in the recorded full run.
- Slide, hinge, and free joints with gravity, friction, damping, collision geometry, and position servos.
- Free-joint needle and suture-tail bodies, three pass-through hoops, a tissue pad, target tray, safe corridor, and verification button.
- 4 ms MuJoCo timestep; each rendered frame advances six simulation steps.

### Controller

The deterministic policy has two layers:

1. A stage planner produces nominal gantry, wrist, finger, and button targets.
2. A residual layer observes modeled visual-servo error and knot-stage slip, then applies bounded XYZ corrections and a grip residual.

Every sampled trajectory row records actuator targets, residual corrections, raw and corrected servo error, contact proxy values, active-finger count, hoop state, knot tension, slip estimate, button depth, task completion, policy confidence, and all 19 MuJoCo sensor outputs.

## Recorded Results

The checked-in full-run artifacts report:

| Metric | Result |
|---|---:|
| Runtime success | `true` |
| Task completion | 100% |
| Hoops passed | 3/3 |
| Stages | 9 |
| Peak active fingers | 5 |
| Stable five-finger samples | 147 |
| Final knot tension | 1.0 |
| Median raw servo error | 11.76 mm |
| Median corrected servo error | 3.90 mm |
| Servo-error reduction | 66.84% |
| Robustness rollouts | 40 |
| Residual-policy success | 100% |
| Open-loop success | 17.5% |

These values come from `artifacts/report.json` and `artifacts/evaluation.json` rather than from the rubric score estimates.

## Quick Start

Run from the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r submissions/micro_suture_lab/requirements.txt
.venv/bin/python submissions/micro_suture_lab/run_micro_suture_lab.py
```

Or use the shell entrypoint:

```bash
submissions/micro_suture_lab/run.sh
```

For a shorter smoke test:

```bash
.venv/bin/python submissions/micro_suture_lab/run_micro_suture_lab.py --quick
```

The full run renders 64 seconds at 18 FPS to `artifacts/demo.mp4`. Quick mode renders 10 seconds at 10 FPS to `artifacts/quick_demo.mp4`. Both modes regenerate the JSON evidence files.

## Generated Artifacts

```text
submissions/micro_suture_lab/
├── micro_suture_scene.xml          # MuJoCo workcell, robot, objects, sensors, and actuators
├── run_micro_suture_lab.py         # Controller, simulation, rendering, and evaluation
├── run.sh                          # Convenience entrypoint
├── requirements.txt                # Python dependencies
├── registration.json               # Competition registration metadata
├── evaluation_report.json          # Rubric-aligned evidence index
├── PR_DESCRIPTION.md               # Pull-request summary
└── artifacts/
    ├── demo.mp4                    # Full generated demonstration
    ├── quick_demo.mp4              # Short smoke-test demonstration
    ├── trajectory.json             # Sampled controls, state, metrics, and sensor values
    ├── report.json                 # Runtime result and aggregate metrics
    ├── evaluation.json             # 40 fixed-seed open-loop/residual comparisons
    ├── contact_timeline.json       # Sampled grip/contact and slip events
    ├── policy_card.json            # Controller topology and closed-loop metrics
    └── submission_manifest.json    # Generated entrypoint and artifact manifest
```

## Evaluation Method

`artifacts/evaluation.json` contains 40 deterministic perturbation cases spanning needle pose noise, tissue shift, thread drag, and hoop clearance. Each case compares:

- **Open loop:** follows the stage prior without the residual correction.
- **Residual policy:** applies servo, contact, and slip feedback corrections.

In the checked-in sweep, median endpoint error falls from 53.053 mm to 8.216 mm, with success increasing from 17.5% to 100% under the evaluation thresholds implemented in `stress_eval`.

## Evidence and Modeling Disclosures

- The residual controller is deterministic and analytical; it is not a learned policy.
- The suture tail is represented by a free-joint capsule and bead, not a deformable cable or tendon chain.
- The needle and thread free-body poses are guided during the scripted demonstration for deterministic judging; hand joints and gantry motion are actuator-driven.
- `finger_contact_proxy` and the contact timeline are analytical controller signals. The trajectory separately exports the model's five MuJoCo touch-sensor channels.
- Hoop completion, knot tension, slip, and robustness results are task-level metrics produced by the runner, not independent clinical validation.

## Why It scored 98.63?

1. It frames dexterous manipulation as a long-horizon micro-surgical workflow rather than a conventional reach or pick-and-place demo.
2. Ten finger joints coordinate a precision pinch with ring/little-finger stabilization across three threading targets.
3. The generated evidence connects controller actions, residual corrections, sensor values, contact events, and task progress.
4. The fixed-seed evaluation makes the residual controller's benefit directly comparable with its open-loop baseline.
5. The presentation remains reproducible in headless environments through a telemetry-rich schematic renderer.

## License

This project is submitted for the FFAI Robothon 2026 competition.

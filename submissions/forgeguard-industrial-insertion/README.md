# ForgeGuard — Closed-Loop Industrial Connector Insertion

ForgeGuard is a MuJoCo industrial-intervention benchmark in which a physical 3-DOF arm must insert a connector probe through randomized, narrow socket guides without exceeding a contact-force limit.

It is designed to demonstrate the parts the Robothon leaderboard rewards: runnable MuJoCo physics, contact and sensor use, a meaningful closed-loop task, recovery behavior, measurable outcomes, and a clear demo video.

## What is physically simulated

- A three-joint actuated robot arm with dynamic joints and position actuators
- A rigid connector probe that collides with upper/lower guide rails and a socket backstop
- Randomized fixture center height, guide clearance, and initial registration error
- MuJoCo contact-force measurements between the probe and the socket geometry
- A force gate and lower-stiffness compliant back-off path for high guide load
- MuJoCo joint-position, frame-position, probe-touch, and wrist-force sensor definitions

This is not an animation. The arm is controlled with damped-least-squares inverse kinematics and MuJoCo actuator dynamics; guide load is read from the active MuJoCo contacts. Fixture registration is an upstream simulated industrial-reference input, not a learned visual-perception claim.

## Run

```bash
python -m pip install -r requirements.txt
python run_forgeguard.py
```

The standard run performs 15 deterministic randomized cases and creates:

```text
outputs/
├── forgeguard_demo.mp4       # 1+ minute telemetry-overlay demo video
├── metrics.json              # benchmark summary and per-case measurements
├── trajectory_samples.json   # sparse, human-readable trajectory evidence
└── scenes/case_XX.xml        # the exact MJCF scene used for every case
```

For a quicker verification pass without rendering video:

```bash
python run_forgeguard.py --cases 3 --no-video
```

## Evaluation metrics

Every case logs:

- success/failure
- guide center and clearance
- registration error
- insertion depth
- final alignment error
- peak guide contact force
- contact samples
- force-gated recovery count

The demo video shows the current controller state and force telemetry so reviewers can connect the visible behavior to the measurements.

## Suggested Robothon PR summary

- **Project name:** ForgeGuard — Closed-Loop Industrial Connector Insertion
- **Robot platform:** 3-DOF MuJoCo industrial manipulator with a rigid connector probe
- **Task goal:** Insert a connector into narrow, randomized industrial guide channels while limiting contact load
- **Technical approach:** Damped-least-squares IK, actuator control, MuJoCo contact-force sensing, and a force-gated compliant back-off path
- **Core features:** randomized tolerance suite, force gate, contact-aware recovery, per-case audit trail, generated video evidence
- **Highlights:** every trial is run from an MJCF scene emitted by the project; all force and position values in `metrics.json` come from the simulation
- **Current limitations:** fixture registration is supplied by a simulated industrial reference instead of a learned visual-perception model; the robot is planar rather than a full mobile manipulator
- **Future work:** RGB-D fixture registration, learned insertion policy, flexible connector/cable dynamics, and hardware-in-the-loop validation

## Submission checklist

Before submitting, replace the placeholder UUID in `registration.json`, copy this folder into `submissions/forgeguard-industrial-insertion/` in your Robothon fork, and include the same UUID in the Pull Request description.

Commit the generated `outputs/forgeguard_demo.mp4`, `outputs/metrics.json`, and `outputs/scenes/` as part of the submission; they are intentionally not ignored by `.gitignore`.

Do not claim the benchmark’s generated numbers until you have run the exact final version you submit.

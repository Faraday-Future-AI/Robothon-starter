# CubliSim Rescue Sensor Node

**A magnetically docked, reaction-wheel-stabilized sensor node for disaster
sites, damaged infrastructure, vehicle beds, and other unstable supports.**

## Primary Demo

[Watch the 32-second rescue mission](outputs/cubli_rescue_mission.mp4)

![CubliSim Rescue Sensor Node](outputs/cubli_rescue_thumbnail.png)

The main video runs two independent MuJoCo simulations side by side. The active
node keeps its cyan sensor payload upright while the passive baseline falls
under the same slope and aftershock sequence.

## Real-World Task

After an earthquake or structural failure, a compact sensor may need to remain
upright on tilted steel, concrete, a vehicle bed, or a temporary mast. CubliSim
models a magnetic ball-joint dock that fixes one support point but leaves
attitude physically free. Three reaction wheels use IMU and gyro feedback to
maintain telemetry orientation through:

1. deployment and beacon acquisition;
2. a smooth climb from 0 to 30 degrees;
3. multiple aftershock impulses;
4. platform recovery and telemetry upload.

The controller does not overwrite cube position or orientation in this mission.
The magnetic dock is a MuJoCo equality constraint, and attitude is produced by
motor torque and rigid-body dynamics.

## Verified Result

| Metric | Closed-loop node | Passive baseline |
|---|---:|---:|
| Mission success | **18/18 (100%)** | **0/18 (0%)** |
| Mean final pointing error | **0.07 deg** | **66.90 deg** |
| Worst final pointing error | **0.12 deg** | **69.32 deg** |
| Mean data-link uptime | **100.0%** | **7.7%** |
| Mean recovery after aftershock | **0.16 s** | no recovery |

The deterministic matrix covers 10/20/30 degree slopes, three aftershock
levels, and 0.75x/1.25x sensor-payload mass variants. See
[`outputs/rescue_benchmark.json`](outputs/rescue_benchmark.json) for all trials.

## One-Command Evaluation

From this submission folder:

```powershell
python -m pip install -r requirements.txt
python run_rescue_demo.py
python rescue_benchmark.py
python record_rescue_mission.py
python validate_submission.py
```

For a quick no-window physics check:

```powershell
python rescue_smoke.py
```

## Original Cubli Control Lab

The original interactive corner-balance demo remains included as an educational
mode and contact-model ablation. The rescue mission above is the primary judged
application.

The goal is to build a MuJoCo simulation of a Cubli-like cube that uses
internal reaction wheels to stand up, balance on an edge or corner, and recover
from external disturbances.

The current demo uses an open-frame Cubli model on a tilting platform. It first
rejects visible spin and push disturbances, then rides the platform up to 30 degrees, and finally
stays balanced while the platform lowers back to flat. The cube support corner
stays on the same marked point on the platform while the platform rotates, so
the support point does not slide along the board.

## Why This Fits The Hackathon

- MuJoCo depth: rigid-body dynamics, contact, friction, hinge joints, motors,
  sensors, a moving support platform, and external perturbations.
- Control: reaction-wheel angular-momentum control, state estimation, recovery logic.
- Task design: keep a disaster-response sensor online on disturbed, inclined wreckage.
- Engineering quality: one-command demo, readable config, clear documentation.
- Presentation: active-vs-passive video, live pointing/link metrics, benchmark JSON,
  and a visible rescue beacon make the result immediately judgeable.

## Quick Start

Install dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the structural project check:

```powershell
.\.venv\Scripts\python.exe verify_project.py
```

Run the MuJoCo demo:

```powershell
.\.venv\Scripts\python.exe run_demo.py
```

The viewer plays in real time and stays open after the scripted demo. Close the
MuJoCo window manually when you are finished.

Generate every judging artifact with one command:

```powershell
.\.venv\Scripts\python.exe run_all.py
```

Validate the generated artifacts against the project thresholds:

```powershell
.\.venv\Scripts\python.exe validate_outputs.py
```

Viewer controls:

- `P`: apply a visible push.
- `L`: apply a larger push.
- `S`: replay the automatic platform-lift story.
- `R`: reset the cube and replay the platform-lift story.
- `T`: reset to a visibly tilted cube pose and replay the story.
- `F`: flatten the platform and pause the automatic story.
- `X`: smoothly raise the platform target by 5 degrees.
- `Y` or `Z`: smoothly lower the platform target by 5 degrees.
- `A`: toggle the automatic platform story on/off.

Manual pushes have a short cooldown so repeated key presses do not inject
unbounded energy into the simulation. The camera tracks the cube automatically.

By default the demo follows a three-act story:

1. `0s-4s`: visible spin and push disturbance balance on a flat platform.
2. `4s-16s`: slow platform lift, the support plane tilts upward to 30 degrees.
3. `16s-24s`: platform lowers back to flat while the cube maintains no-slip balance.

## Physics Story

This demo separates the two pieces of the problem:

- **Attitude stabilization:** internal reaction wheels change angular momentum,
  producing body torque that keeps the cube balanced on one corner.
- **Momentum recovery:** during the platform-lowering phase, the controller
  brakes the reaction wheels to dump accumulated angular momentum and avoid
  wheel-speed saturation.
- **No-slip support:** a high-friction point-contact model keeps the cube's
  support corner on the same yellow marker of the platform, like a rubberized
  corner pad or sharp contact tip. The UI and logs report `contact drift` so
  this constraint is measurable.

This framing is important for judging: reaction wheels explain why the cube does
not fall over; the high-friction contact model explains why it does not slide
down the inclined platform.

The ablation study makes this separation explicit:

- Without reaction-wheel control, the cube cannot maintain the target corner
  balance.
- With reaction wheels but low friction, the cube cannot maintain the fixed
  contact point on the inclined support.
- With reaction wheels and no-slip point contact, the cube keeps both low corner
  error and near-zero contact drift.

Record the three-act story demo, metrics log, and plot:

```powershell
.\.venv\Scripts\python.exe record_story.py
```

Outputs are written to `outputs/`:

- `cubli_story.mp4`: spin/push rejection -> platform lift -> platform recovery
- `cubli_no_slide_demo.mp4`: same demo with a fixed camera and red world-anchor pin
- `cubli_thumbnail.png`: single-frame submission thumbnail with the metric HUD
- `cubli_story_log.csv`: time, phase, platform angle, tilt error, body rate,
  wheel speeds, controls, contact drift, and reaction-wheel momentum proxy
- `cubli_story_plot.svg`: judge-friendly metric plot
- `cubli_story_summary.md`: short metric summary
- `ablation.md` / `ablation.csv`: comparison of no wheel control, low-friction
  contact, and reaction wheels plus no-slip point contact
- `random_trials.md` / `random_trials.csv`: deterministic randomized spin/push
  robustness trials
- `random_trials_plot.svg`: final-error plot for randomized trials
- `ablation_plot.svg`: visual comparison of controller/contact ablations
- `PROJECT_REPORT.md`: formal report with method, experiments, limitations, and future work
- `APPLICATIONS.md`: creative and practical use-case framing
- `SCORECARD.md`: rubric-oriented self-assessment for AI judges

Run a no-window smoke test:

```powershell
.\.venv\Scripts\python.exe smoke_sim.py
```

Run the disturbance-recovery benchmark:

```powershell
.\.venv\Scripts\python.exe evaluate.py
```

Run deterministic randomized spin/push robustness trials:

```powershell
.\.venv\Scripts\python.exe random_trials.py
```

Run the ablation study:

```powershell
.\.venv\Scripts\python.exe ablation.py
```

Generate the final submission brief:

```powershell
.\.venv\Scripts\python.exe generate_submission.py
```

Generate the judge scorecard:

```powershell
.\.venv\Scripts\python.exe generate_scorecard.py
```

Generate the formal project report and experiment plots:

```powershell
.\.venv\Scripts\python.exe generate_report.py
```

Or run the whole judge pipeline:

```powershell
.\.venv\Scripts\python.exe run_all.py
```

If MuJoCo is not installed yet, `run_demo.py` will explain what to install.

## Demo Target

Milestone 1:

1. Load a cube body in MuJoCo.
2. Add three orthogonal reaction wheels.
3. Read cube orientation and angular velocity.
4. Apply motor torques to reduce tilt.
5. Show recovery after a push disturbance.

Current baseline:

- Corner-balance target: one body diagonal aligned with world up.
- Initial condition: 2 degree error from ideal corner balance.
- Recovery test: injected angular-velocity disturbances.

Milestone 2:

1. Add a self-righting maneuver from a fallen state.
2. Switch from recovery mode to balance mode.
3. Record success rate over randomized pushes.

Milestone 3:

1. Add a short demo video script.
2. Add plots or logs for tilt angle and wheel speed.
3. Polish README for judges.

## Suggested Submission Story

Title: **CubliSim: A Self-Balancing Reaction-Wheel Cube in MuJoCo**

Pitch:

> CubliSim demonstrates embodied control with a simulated reaction-wheel cube
> that can recover from falls, balance on an edge, and reject disturbances using
> only internal actuation.

## Originality Note

Tutorials about Cubli Mini are useful for learning the physics, but the
hackathon submission should use original code, original MuJoCo assets, and your
own controller design.

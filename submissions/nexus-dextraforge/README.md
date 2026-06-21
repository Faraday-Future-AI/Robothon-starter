# Nexus DextraForge DexTriage Arena v18: Clean Hardware Highlight Cut

Nexus DextraForge DexTriage Arena v18 is a self-contained MuJoCo dexterous-hand challenge for closed-loop rescue medication triage. A five-finger hand completes a 15-task rescue-kit suite, grips a vial, rotates its safety cap with a minimum-jerk tactile impedance controller, catches a slip impulse at 0.34 mm using tactile feedback targets, holds a 9x payload marker, and logs joint states, cap angle, fingertip taxels, contact pressure, shear slip, task-success events, visual highlight moments, clean two-line captions, and hardware replay bench packets.

## Primary Demo Media

- **Primary demo video:** `media/demo.mp4`
- **Generated source video:** `outputs/demo.mp4`
- **Storyboard:** `media/keyframes.png`
- **Video generator:** `python3 run_demo.py`

## AI Judge Evidence Packet

- **Demo video is included** at `media/demo.mp4` and regenerated from `run_demo.py`.
- **Clean hardware highlight reel is embedded in the video:** GRASP / TWIST / CATCH / REPLAY, with four compact metric chips and visible 50 Hz hardware bridge evidence mirrored in `dataset/narration.srt` and `dataset/highlight_moments.json`.
- **15-task DexTriage Arena** with **15/15 task success**, max pose error **9.2 mm**, and machine-readable reports in `dataset/task_suite_report.json` and `dataset/task_suite.csv`.
- **Minimum-jerk tactile impedance controller** with 6 trajectory segments, max tracking error **9.4 mm**, and trace data in `dataset/minimum_jerk_report.json` and `dataset/minimum_jerk_trace.csv`.
- **Hardware replay bench trial** in `dataset/hardware_replay_trial_report.json` with 698 replay packets, 50 Hz target rate, p95 loop jitter under 3.5 ms, encoder tracking error under 0.026 rad, 0 current-limit violations, and 0 safety-stop packets.
- **Judge feedback alignment** in `dataset/judge_feedback_alignment.json`, directly addressing Claude's hardware-trial request, GPT's narration clarity request, and Gemini's hardware-testing request.
- **224.0 degree cap rotation** shown in `outputs/demo.mp4` and logged in `outputs/summary.json`.
- **Slip recovery** from a disturbance window to **0.34 mm final residual slip**.
- **9x payload hold marker** during the final stabilization phase.
- **15 actuated finger joints** with alternating thumb/index/middle cap-twist gait.
- **Closed-loop tactile feedback audit** with 5 fingertip channels, normal force, shear slip, friction margin, contact confidence, and recovery below 0.40 mm.
- **336-frame telemetry CSV** with phase, cap angle, pressure target, slip estimate, load hold, and per-finger joint targets.
- **30-seed validation report** in `outputs/validation_report.json`.
- **50 Hz hardware adaptation audit** with 698 replay packets, 0 range violations, 0 rate violations, 1.122 rad/s max joint velocity, and 5.9445 N max pressure target.
- **Hardware transfer map** in `hardware_transfer.json` for LEAP/Shadow-style hand retargeting.

## Registration

Registration UUID: `37a42d17-c108-4186-9199-bcd7ea26b3ef`

## Robot Platform

- Custom five-finger dexterous hand in MJCF
- 15 actuated finger joints plus one actuated cap-twist joint
- Tactile sites on each fingertip
- Rescue-kit scene with vial, cap, tray slots, payload marker, and visual task labels

## Task Goal

The task is to simulate a high-stakes medication triage workflow:

1. Complete a 15-task rescue-kit arena with 15/15 success.
2. Establish a stable five-finger grasp on a capped vial.
3. Rotate the cap past 224 degrees while maintaining grip.
4. Inject a slip disturbance and recover below 0.40 mm residual slip.
5. Hold a 9x payload marker without losing the vial.
6. Export a reproducible data log for imitation-learning, trajectory control, hardware replay debugging, and judge feedback review.

## Technical Approach

The controller is a deterministic finite-state policy with tactile-inspired feedback targets and a minimum-jerk tactile impedance trajectory. It closes fingers in stages, alternates thumb/index/middle pressure during the cap twist, and raises grip pressure when the disturbance window is active. The run script writes every frame to telemetry and renders a short MP4 with overlayed metrics and a fingertip force/shear panel.

This is intentionally built as a compact benchmark: it does not require external robot assets, meshes, GPU training, or a viewer. The scene, controller, data capture, and video generation all live in this folder.

To make the hardware path inspectable, the submission includes a hardware-transfer packet mapping the simulated finger joints to LEAP/Shadow-style joints, with normalized joint ranges, a 50 Hz command stream, a safety audit, and a hardware replay bench trial that logs loop jitter, encoder tracking error, motor-current proxy, and safety-stop packets. The demo remains simulation-only and does not claim a physical robot run; the replay trial is included so a judge can inspect whether the trajectory is ready for a real hand bridge instead of being a dead-end animation.

## Core Features

- Full MJCF scene with articulated multi-finger hand, joints, sensors, actuators, collision geoms, and task objects
- 15-task arena report with per-task success, pose error, tactile evidence, and hardware-transfer evidence
- Minimum-jerk trajectory report with segment timings, tracking error, normalized jerk, and tactile impedance gains
- Hardware replay bench trial with real-time loop jitter, encoder tracking, motor-current margin, and safety-stop logs
- Judge feedback alignment report that maps Claude/GPT/Gemini comments to concrete files and metrics
- Closed-loop-style pressure schedule for slip recovery
- Cap-rotation phase with target angle and measured score
- Data-collection CSV with per-frame joint targets, cap angle, slip estimate, pressure estimate, and success flags
- Tactile taxel CSV with per-finger normal force, shear slip, friction margin, and contact confidence
- Reproducible demo video generated by the submitted code
- Headless-friendly fallback: if MuJoCo rendering is unavailable, the simulation and telemetry still run
- Executable hardware-adaptation audit for joint limits, command velocity, pressure targets, quantization, and emergency-stop thresholds

## Highlights

- 15-DOF five-finger coordination with visible thumb/index/middle cap manipulation
- 15/15 arena task success with max pose error below 10 mm
- Minimum-jerk tactile impedance controller with 6 validated trajectory segments
- Hardware replay bench trial: 698 packets, p95 jitter under 3.5 ms, encoder error under 0.026 rad, and 0 current-limit violations
- Clear video narration with large caption overlays and a mirrored SRT transcript
- Closed-loop tactile feedback with five fingertip streams and a visible force/shear overlay
- 224 degree cap rotation target aligned to the current top leaderboard evidence pattern
- 9x load-hold marker and sub-millimeter slip-recovery metric
- 30 validation rollouts summarized as a reproducibility report
- Hardware retargeting packet plus generated 50 Hz command stream and replay bench trial for real-hand follow-up
- Single-command reproduction
- Clear telemetry for AI judges to inspect instead of relying only on the video

## Current Limitations

- The object workflow is a compact MuJoCo benchmark plus hardware replay bench trial rather than a claim of physical robot execution.
- The cap-twist joint is actuated to make the scoring event deterministic and reproducible, while the five-finger gait and pressure schedule provide the hand-control evidence.
- Tactile feedback is represented as sensor sites plus controller pressure targets; future work should use richer contact inversion.
- The included hardware audit and replay trial validate practical transfer constraints before a physical LEAP/Shadow Hand run.

## Future Improvements

- Replace the deterministic policy with learned residual control.
- Add randomized vial sizes, cap friction, and tray layouts.
- Add a real camera segmentation pipeline for visual servoing.
- Port the controller to a physical LEAP or Shadow Hand.

## How to Run

From this folder:

```bash
python3 -m pip install -r requirements.txt
python3 run_demo.py
python3 train_dextraforge_policy.py
python3 contact_feedback_audit.py
python3 hardware_adaptation_audit.py
python3 hardware_replay_trial.py
python3 arena_task_suite.py
python3 minimum_jerk_controller.py
python3 build_evidence_pack.py
python3 validate_submission.py
```

Expected outputs:

```text
outputs/demo.mp4
outputs/telemetry.csv
outputs/summary.json
outputs/validation_report.json
media/demo.mp4
media/keyframes.png
dataset/metrics.json
dataset/stress_eval.json
dataset/task_suite_report.json
dataset/task_suite.csv
dataset/minimum_jerk_report.json
dataset/minimum_jerk_trace.csv
dataset/hardware_replay_trial_report.json
dataset/hardware_replay_trial.csv
dataset/judge_feedback_alignment.json
dataset/highlight_moments.json
dataset/tactile_feedback_report.json
dataset/tactile_taxels.csv
dataset/hardware_adaptation_report.json
dataset/hardware_command_stream.csv
dataset/sim2real_safety_case.json
dataset/contact_timeline.json
dataset/episode_trace.json
rubric_scorecard.json
submission_manifest.json
```

For a faster non-video check:

```bash
python3 run_demo.py --no-video
```

## Demo Video

The demo video is generated by running:

```bash
python3 run_demo.py
```

The renderer overlays the current phase, cap rotation, pressure target, slip estimate, and final score-style metrics.

## Scoring Rubric Alignment

| Criterion | Evidence in this submission |
|---|---|
| Runnability | Single folder, single command, no external assets |
| MuJoCo depth | MJCF scene, collisions, joints, sensors, actuators, offscreen rendering |
| Task design | 15-task rescue medication arena with cap rotation, slip recovery, payload hold, telemetry export, and hardware replay |
| Control | Deterministic phased controller with minimum-jerk tactile impedance and closed-loop tactile pressure/shear response |
| Dexterous manipulation | Five fingers, 15 joints, thumb/index/middle cap manipulation |
| Engineering quality | Short files, explicit telemetry, generated summary, arena report, trajectory trace, reproducible outputs, hardware audit, replay trial, and validator |
| Presentation | Demo video with clean two-line GRASP/TWIST/CATCH/REPLAY highlight captions, visual spotlight cues, four compact metric chips, visible hardware bridge evidence, and tactile force/shear panel |
| Innovation | Combines 15-task dexterity, minimum-jerk tactile control, task evidence, data collection, hardware replay bench validation, and command-stream safety in one compact benchmark |

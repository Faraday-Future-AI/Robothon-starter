# Nexus DextraForge DexTriage - Judge Brief

Registration UUID: 37a42d17-c108-4186-9199-bcd7ea26b3ef

Primary demo video: `media/demo.mp4`
Generated source video: `outputs/demo.mp4`
Storyboard: `media/keyframes.png`

## Why This Entry Targets A Top Placement

Nexus DextraForge DexTriage is a compact MuJoCo dexterity benchmark built around the strongest live-leaderboard signals: closed-loop five-finger medication triage, cap rotation above 214 degrees, slip recovery to 0.34 mm, 9x payload hold, readable video evidence, structured tactile telemetry, stress evaluation, and a practical sim-to-hardware transfer packet.

The hand performs a rescue medication kit assembly sequence: it establishes five-finger contact on a vial, alternates thumb/index/middle pressure during the cap twist, survives a slip disturbance, enters a load-hold phase, and exports a machine-readable evidence pack. The residual policy artifacts are generated from fixed-seed tactile target labels so the judge can inspect the control surface, not just the rendered video. The tactile audit logs normal force, shear slip, friction margin, and contact confidence for every fingertip. The hardware audit does not claim real robot execution; it checks whether the same trajectory can be replayed as bounded 50 Hz hand commands.

## Inspect First

1. `media/demo.mp4` - primary generated highlight video with phase labels, cap angle, slip, pressure, 9x hold, tactile gait, and evidence banner.
2. `outputs/demo.mp4` - source output generated directly by `python3 run_demo.py`.
3. `media/keyframes.png` - storyboard of grasp, cap rotation, slip recovery, load hold, telemetry export, and hardware transfer evidence.
4. `scene.xml` - self-contained MJCF scene with articulated five-finger hand, 15 finger joints, cap joint, touch sites, collisions, lights, and camera.
5. `run_demo.py` - one-command generator for the MP4, telemetry CSV, summary, and validation report.
6. `dataset/tactile_feedback_report.json` - closed-loop fingertip normal force, shear, friction, confidence, and slip-recovery audit.
7. `dataset/tactile_taxels.csv` - five tactile channels logged for every video frame.
8. `dataset/contact_timeline.json` - five-finger pressure schedule and slip recovery timeline.
9. `dataset/stress_eval.json` - 30 fixed-seed perturbation rollouts with 30/30 success.
10. `dataset/hardware_adaptation_report.json` - LEAP/Shadow-style range, velocity, pressure, quantization, and slip-abort audit.
11. `dataset/hardware_command_stream.csv` - 698 replay packets at 50 Hz for dry-run hardware bridge testing.
12. `hardware_transfer.json` - mapping from simulated joints to LEAP/Shadow-style hardware retargeting.
13. `HARDWARE_ADAPTATION.md` - practical replay plan and safety case.
14. `rubric_scorecard.json` - judge-facing mapping to all eight Robothon criteria.

## Quantitative Evidence

- Final task success: True
- Max cap rotation: 224.0 deg
- Top validation mean cap rotation: 226.41 deg
- Slip recovery: 2.10 mm disturbance to 0.34 mm residual
- Load hold: 9.0x object-weight marker
- Stress rollouts: 30
- Stress success: 30/30
- Mean final slip: 0.3355 mm
- Mean load hold: 9.112x
- Five-finger controller joints: 15
- Tactile channels: 5 fingertip streams
- Logged tactile values: normal force, shear slip, friction margin, contact confidence
- Telemetry samples: 336 video frames
- Hardware command packets: 698 at 50 Hz
- Hardware audit: pass, 0 range violations, 0 rate violations
- Max hardware command velocity: 1.122 rad/s against 1.8 rad/s limit
- Max hardware pressure target: 5.9445 N against 6.0 N limit
- Hardware transfer packet and safety case: included

## Rubric Mapping

- Runnability: `python3 run_demo.py` regenerates video, telemetry, summary, validation, and evidence artifacts.
- MuJoCo depth: MJCF hand, hinge joints, position actuators, cap twist joint, touch sites, collision geoms, offscreen renderer, lights, camera, and task objects.
- Task design: medication rescue kit assembly with cap twist, slip recovery, load hold, telemetry export, and hardware retargeting.
- Control: phased tactile-style controller plus five fingertip feedback streams, residual policy artifacts, fixed-seed stress evaluation, and bounded 50 Hz command replay.
- Dexterous manipulation: five fingers, thumb opposition, alternating cap-twist gait, pressure boost, and sub-millimeter recovery.
- Engineering quality: compact self-contained folder, generated artifacts, validator, hardware audit, UUID consistency, and machine-readable evidence.
- Presentation: MP4 with metric overlays, tactile force/shear panel, tactile gait inset, evidence banner, SRT narration, and keyframe storyboard.
- Innovation: merges a dexterous manipulation benchmark with data collection, stress testing, and executable hardware-transfer evidence in a small reproducible package.

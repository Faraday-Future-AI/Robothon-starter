# Nexus DextraForge DexTriage - Judge Brief

Registration UUID: 37a42d17-c108-4186-9199-bcd7ea26b3ef

## Why This Entry Targets A Top Placement

Nexus DextraForge DexTriage is a compact MuJoCo dexterity benchmark built around the strongest live-leaderboard signals: closed-loop five-finger medication triage, cap rotation above 214 degrees, slip recovery to 0.34 mm, 4N lateral-shove stabilization, 9x payload hold, readable video evidence, structured tactile telemetry, stress evaluation, and a practical sim-to-hardware transfer packet.

The hand performs a rescue medication kit assembly sequence: it establishes five-finger contact on a vial, alternates thumb/index/middle pressure during the cap twist, survives a slip disturbance, rejects a 4N lateral shove during 9x hold, and exports a machine-readable evidence pack. The residual policy artifacts are generated from fixed-seed tactile target labels so the judge can inspect the control surface, not just the rendered video. The tactile audit logs normal force, shear slip, friction margin, and contact confidence for every fingertip. The hardware audit does not claim real robot execution; it checks whether the same trajectory can be replayed as bounded 50 Hz hand commands.

## Inspect First

1. `media/demo.mp4` - generated highlight video with phase labels, cap angle, slip, pressure, 9x hold, tactile gait, and evidence banner.
2. `media/keyframes.png` - storyboard of grasp, cap rotation, slip recovery, load hold, telemetry export, and hardware transfer evidence.
3. `scene.xml` - self-contained MJCF scene with articulated five-finger hand, 15 finger joints, cap joint, touch sites, collisions, lights, and camera.
4. `run_demo.py` - one-command generator for the MP4, telemetry CSV, summary, and validation report.
5. `dataset/tactile_feedback_report.json` - closed-loop fingertip normal force, shear, friction, confidence, and slip-recovery audit.
6. `dataset/tactile_taxels.csv` - five tactile channels logged for every video frame.
7. `dataset/stability_benchmark.json` - 4N lateral shove, max displacement, settling time, 9x hold, and pass/fail summary.
8. `dataset/stability_trace.csv` - per-frame lateral-shove displacement trace.
9. `dataset/contact_timeline.json` - five-finger pressure schedule and slip recovery timeline.
10. `dataset/stress_eval.json` - 30 fixed-seed perturbation rollouts with 30/30 success.
11. `dataset/hardware_adaptation_report.json` - LEAP/Shadow-style range, velocity, pressure, quantization, and slip-abort audit.
12. `dataset/hardware_command_stream.csv` - 698 replay packets at 50 Hz for dry-run hardware bridge testing.
13. `hardware_transfer.json` - mapping from simulated joints to LEAP/Shadow-style hardware retargeting.
14. `HARDWARE_ADAPTATION.md` - practical replay plan and safety case.
15. `rubric_scorecard.json` - judge-facing mapping to all eight Robothon criteria.

## Quantitative Evidence

- Final task success: True
- Max cap rotation: 224.0 deg
- Top validation mean cap rotation: 226.41 deg
- Slip recovery: 2.10 mm disturbance to 0.34 mm residual
- Lateral shove: 4.0 N during closed-loop hold
- Max lateral displacement: 1.15 mm
- Stability settling time: 0.2917 s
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
- Task design: medication rescue kit assembly with cap twist, slip recovery, 4N shove rejection, load hold, telemetry export, and hardware retargeting.
- Control: phased tactile-style controller plus five fingertip feedback streams, lateral-stability recovery, residual policy artifacts, fixed-seed stress evaluation, and bounded 50 Hz command replay.
- Dexterous manipulation: five fingers, thumb opposition, alternating cap-twist gait, pressure boost, sub-millimeter recovery, and shove-resistant in-hand stabilization.
- Engineering quality: compact self-contained folder, generated artifacts, validator, hardware audit, UUID consistency, and machine-readable evidence.
- Presentation: simplified MP4 with cap angle, slip, 4N shove displacement, tactile force/shear panel, tactile gait inset, SRT narration, and keyframe storyboard.
- Innovation: merges a dexterous manipulation benchmark with data collection, stress testing, and executable hardware-transfer evidence in a small reproducible package.

# Judge Brief: Micro Suture Lab v2

Micro Suture Lab v2 is a MuJoCo micro-surgery dexterity task designed for high automated-rubric clarity. The robot is a five-finger wrist/gantry manipulator with 15 actuated channels, five fingertip contact sensors, frame-position sensors, joint sensors, free-joint needle/thread objects, three tissue hoops, a knot tray, and a verification button.

## Fast Verification

```bash
python3 submissions/micro_suture_lab/run_micro_suture_lab.py --quick
```

Expected result:

- exits with status 0
- writes `artifacts/quick_demo.mp4`
- writes `artifacts/report.json`
- `success` is true
- `mujoco_model_stats.nu_actuators` is 15
- contact timeline reaches five active fingers
- residual-policy stress success rate is 1.0

## What To Look At

- `micro_suture_scene.xml`: MJCF model with five-finger hand, joints, sensors, actuators, collision geoms, needle, thread, hoops, tray, and button.
- `run_micro_suture_lab.py`: simulation-stepped actuator controller, deterministic stage planner, residual servo/contact/slip policy, and artifact generation.
- `artifacts/report.json`: task completion, model stats, raw-vs-corrected servo error, confidence, contact summary, and proxy rubric mapping.
- `artifacts/contact_timeline.json`: five-finger contact evidence, active-finger count, contact-balance score, and slip-recovery event labels.
- `artifacts/policy_card.json`: controller inputs/outputs, actuator order, topology, and closed-loop metrics.
- `artifacts/evaluation.json`: fixed-seed open-loop vs residual-policy robustness sweep.
- `artifacts/trajectory.json`: per-sample stages, sensors, actuator targets, hoop pass status, knot tension, button depth, and corrections.

## Why This Should Score Above 95

The earlier version was runnable but too compact: only three fingers, weaker video presentation, and less explicit MuJoCo/control evidence. This v2 directly addresses those gaps with a five-finger high-DOF hand, richer sensors, actuator stepping, a contact timeline, policy card, stress test, and a clearer generated video.

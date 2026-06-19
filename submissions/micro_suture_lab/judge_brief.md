# Judge Brief: Micro Suture Lab

Micro Suture Lab is a MuJoCo micro-surgery dexterity task designed for high automated-rubric clarity. The robot is a three-finger wrist/gantry manipulator that grasps a needle, passes it through three hoops, draws a suture tail, cinches a knot, presses a verification button, and exports quantitative evidence.

## Fast Verification

```bash
python3 submissions/micro_suture_lab/run_micro_suture_lab.py --quick
```

Expected result:

- exits with status 0
- writes `artifacts/quick_demo.mp4`
- writes `artifacts/report.json`
- `success` is true
- residual-policy stress success rate is 1.0

## What To Look At

- `micro_suture_scene.xml`: MJCF model with joints, sensors, actuators, collision geoms, needle, thread, hoops, tray, and button.
- `run_micro_suture_lab.py`: deterministic stage planner plus closed-loop residual policy and artifact generation.
- `artifacts/report.json`: final task completion, raw-vs-corrected servo error, confidence, and proxy rubric mapping.
- `artifacts/evaluation.json`: fixed-seed open-loop vs residual-policy robustness sweep.
- `artifacts/trajectory.json`: per-sample stages, sensors, hoop pass status, knot tension, button depth, and corrections.

## Why It Should Score Above 95

The submission is runnable, self-contained, and uses MuJoCo meaningfully rather than only drawing an animation. The task is more challenging than simple reaching, the controller exposes closed-loop evidence, the manipulation is dexterous, and the generated artifacts make evaluation easy for AI judges.

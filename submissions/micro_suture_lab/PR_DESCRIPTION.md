Registration UUID: d4d194e1-f169-424e-ad86-ec2dc1953d52

## Project Summary

- Project name: Micro Suture Lab v2
- Robot platform: Procedural MuJoCo wrist/gantry hand with five fingers, 15 actuated channels, needle, suture tail, hoops, tray, frame/joint/touch sensors, and verification button.
- Task goal: Grasp a surgical needle, thread three tissue hoops, draw a suture tail, cinch a knot with slip recovery, verify with a button press, and export trajectory/contact/policy artifacts.
- Technical approach: Deterministic stage planner plus closed-loop residual servo/contact/slip correction, with fixed-seed open-loop vs residual-policy robustness evaluation.
- Core features: MJCF scene, free-joint objects, collision geometry, 15 position actuators, 19 sensors, generated MP4, trajectory JSON, report JSON, evaluation JSON, contact timeline, policy card, rubric scorecard, and judge brief.

## How To Run

```bash
python3 -m pip install -r requirements.txt
python3 submissions/micro_suture_lab/run_micro_suture_lab.py
```

Quick smoke test:

```bash
python3 submissions/micro_suture_lab/run_micro_suture_lab.py --quick
```

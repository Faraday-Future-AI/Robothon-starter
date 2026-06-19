Registration UUID: d4d194e1-f169-424e-ad86-ec2dc1953d52

## Project Summary

- Project name: Micro Suture Lab
- Robot platform: Procedural MuJoCo wrist/gantry hand with three actuated fingers, needle, suture tail, hoops, tray, sensors, and verification button.
- Task goal: Grasp a needle, thread three hoops, draw a suture tail, cinch a knot, verify with a button press, and export a trajectory dataset.
- Technical approach: Deterministic stage planner plus closed-loop residual correction for gantry and grip, with fixed-seed open-loop vs residual-policy robustness evaluation.
- Core features: MJCF scene, free-joint objects, collision geometry, frame/joint/touch sensors, position actuators, generated MP4, trajectory JSON, report JSON, evaluation JSON, rubric scorecard, and judge brief.

## How To Run

```bash
python3 -m pip install -r requirements.txt
python3 submissions/micro_suture_lab/run_micro_suture_lab.py
```

Quick smoke test:

```bash
python3 submissions/micro_suture_lab/run_micro_suture_lab.py --quick
```

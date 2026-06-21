# Rubric Map - VoltGuard EV Safety Lab

| Criterion | Implementation | Evidence |
|---|---|---|
| Reproducibility | One-command demo, verifier, generated metrics and dataset | `python demo.py`, `python verify_submission.py` |
| MuJoCo depth | MJCF robot, free objects, slide/hinge joints, collision geoms, sensors, actuators, cameras | `scene.xml`, `outputs/mujoco_check.json` |
| Task design | EV battery-pack emergency response mission | README mission phases, video HUD |
| Control | Minimum-jerk staged base/arm/gripper plan | `demo.py`, control telemetry overlay |
| Dexterity/manipulation | E-stop press, service disconnect pull, fire blanket placement | Video phases 4, 6, and 8 |
| Engineering quality | Small modular scripts and explicit outputs | README, `data_collection.py`, `verify_submission.py` |
| Presentation | 64-second generated demo with HUD and audit panel | `outputs/demo.mp4`, `outputs/poster.png` |
| Innovation | EV thermal runaway response scenario | Mission narrative and safety dataset |

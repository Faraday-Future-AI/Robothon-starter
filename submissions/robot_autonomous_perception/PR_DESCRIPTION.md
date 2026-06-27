## Robot Autonomous Perception

Registration UUID: fd793b35-a006-4607-81de-339ec1bf4757

### Project Summary

Robot Autonomous Perception is a MuJoCo autonomous navigation submission using the existing Futurist humanoid robot model. The robot crosses a realistic obstacle corridor with construction cones, split stairs at multiple slopes, crates, curbs, a gap, a traffic barrier, a fallen sidewalk sign, a ramp, and pipe clutter.

### Key Features

- Uses `assets/Futurist/futurist.urdf` as the humanoid robot platform.
- Builds a MuJoCo obstacle course from structured real-world obstacle metadata and recognizable 3D object assemblies.
- Computes local perception costs for left / center / right lanes at each checkpoint.
- Chooses actions autonomously from perceived terrain: walk clear, move left, move right, avoid blocked lanes, and ascend stairs.
- Exports a demo video, route trajectory, decision trace, and summary report.
- Uses EGL automatically in headless runs, with a schematic fallback only if real MuJoCo rendering is unavailable.

### Run Instructions

```bash
.venv/bin/python -m pip install -r submissions/robot_autonomous_perception/requirements.txt
.venv/bin/python submissions/robot_autonomous_perception/run_robot_autonomous_perception.py
.venv/bin/python submissions/robot_autonomous_perception/validate_submission.py
```

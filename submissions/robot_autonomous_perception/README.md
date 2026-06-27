# Robot Autonomous Perception

**FFAI Robothon 2026 — Autonomous Navigation / Perception Submission**

Robot Autonomous Perception uses the packaged Futurist humanoid robot model to cross a corridor filled with real-world obstacle types: separated stairs with different slopes, construction cones, delivery crates, curbs, a broken paver gap, a traffic barrier, a fallen sidewalk sign, a service ramp, and pipe clusters.

The robot is not assigned a fixed path through the course. At each checkpoint it builds a local three-lane perception cost map from the obstacles ahead, scores left / center / right options, and chooses whether to keep walking, move left, move right, or ascend a passable stair/ramp obstacle. The generated video shows the walking robot, the obstacle field, colored scan choices, and a decision beacon for the currently selected route.

## Robot Platform

- Existing model: `assets/Futurist/futurist.urdf`
- Robot type: humanoid walking robot
- Simulation: MuJoCo URDF import with added free base, obstacle geoms, lane surfaces, decision markers, lights, and camera
- Gait: procedural humanoid walking gait driven by the selected autonomous route, with higher knee/toe lift on stair and ramp decisions

## Autonomous Perception Logic

1. Load obstacle metadata from `course_obstacles.json`.
2. At each perception checkpoint, inspect nearby obstacles in all three lanes.
3. Convert observed geometry into traversal costs:
   - High crates, posts, signs, and barriers are blocked.
   - Gaps are avoided.
   - Curbs, ramps, and stairs are traversable with height/slope penalties.
   - Lateral lane changes have a cost, so the robot climbs reasonable stairs instead of always dodging.
4. Pick the lowest-cost lane and action.
5. Generate waypoints from the decisions, then animate the existing Futurist humanoid model walking over the selected route.

The checked-in decision artifact demonstrates all required behaviors:

- `ascend_stairs` at the 12 degree split stairs
- move left to avoid the broken paver gap
- move right when the left lane and center lane are blocked
- return center to avoid pipe clutter
- `ascend_stairs` at the final 16 degree stair set

## Quick Start

Run from the repository root:

```bash
.venv/bin/python -m pip install -r submissions/robot_autonomous_perception/requirements.txt
.venv/bin/python submissions/robot_autonomous_perception/run_robot_autonomous_perception.py
```

Short smoke test:

```bash
.venv/bin/python submissions/robot_autonomous_perception/run_robot_autonomous_perception.py --quick
```

Validate the package:

```bash
.venv/bin/python submissions/robot_autonomous_perception/validate_submission.py
```

## Outputs

```text
submissions/robot_autonomous_perception/
├── course_obstacles.json
├── run_robot_autonomous_perception.py
├── validate_submission.py
├── requirements.txt
├── registration.json
├── PR_DESCRIPTION.md
├── JUDGE_BRIEF.md
├── rubric_scorecard.json
├── README.md
└── artifacts/
    ├── robot_autonomous_perception_demo.mp4
    ├── robot_autonomous_perception_trajectory.json
    ├── robot_autonomous_perception_decisions.json
    └── robot_autonomous_perception_report.json
```

The runner automatically selects MuJoCo EGL rendering when no display is present, so headless machines can still export a real 3D Futurist humanoid video. If EGL is unavailable, it falls back to a deterministic top-down schematic generated from the same route, perception, and decision state.

## Current Limitations

- The locomotion is a kinematic gait controller rather than a learned whole-body balance policy.
- Perception uses structured obstacle geometry from the MuJoCo course metadata instead of camera/depth images.
- The planner is local and explainable; it does not run global search across every future obstacle.

Registration UUID: `fd793b35-a006-4607-81de-339ec1bf4757`

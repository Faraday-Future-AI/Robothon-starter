# Judge Brief

Robot Autonomous Perception focuses on autonomy and task design. The Futurist humanoid receives no hand-authored final route. Instead, the runner loads obstacle metadata, evaluates local lane costs, records every option, and selects a lane/action at each checkpoint. The MuJoCo scene uses assembled 3D objects for cones, crates, stairs, curbs, gaps, traffic barriers, signage, ramps, and pipes rather than single anonymous obstacle blocks.

The important files to inspect are:

- `run_robot_autonomous_perception.py`: Futurist humanoid import, 3D obstacle assembly, perception scoring, route selection, humanoid gait animation, rendering, and artifact export.
- `course_obstacles.json`: real-world obstacle definitions.
- `artifacts/robot_autonomous_perception_decisions.json`: full perception cost map and chosen action at each checkpoint.
- `artifacts/robot_autonomous_perception_demo.mp4`: generated run evidence.
- `artifacts/robot_autonomous_perception_report.json`: aggregate metrics.

Expected decision behavior includes stair ascent, left avoidance, right avoidance, and final goal completion.

# Shelf Sort Bot

**Registration UUID:** `b0b98697-ac34-4dd3-a886-ddea8519436d`

A self-contained MuJoCo workcell in which a 5-DoF manipulator tidies a bench by
picking up loose cubes and dropping each one into the bin that matches its
colour. The whole scene is procedurally described in MJCF, so the submission
runs anywhere MuJoCo runs, with no external meshes and no GPU.

| | |
|---|---|
| Project name | Shelf Sort Bot |
| Participant | SortBotDev |
| AI tool used | Claude Code |
| Direction | Long-horizon tasks |
| Robot platform | Custom 5-DoF serial arm with a coupled parallel-jaw gripper (MJCF, defined in `scene.xml`) |
| Physics engine | MuJoCo 3.x |

## Task goal

Three cubes (red, green, blue) start in random poses in the front half of the
bench. The robot has to move every cube into the bin of the same colour at the
back of the bench. A cube counts as sorted when its centre is inside the bin
footprint and resting near the bin floor.

The task is deliberately long-horizon: each cube requires eight sequential
sub-goals (approach, descend, grasp, lift, transfer, align, release, retreat),
so twenty-four consecutive sub-goals must succeed for a perfect episode. A
slipped grasp or a mistimed release is immediately visible in the score.

## Technical approach

1. **Scene.** `scene.xml` builds the bench, the arm, three open-top bins and three
   free-floating cubes. Contacts use the elliptic friction cone, the fingers
   have high-friction pads, and a joint equality constraint couples the two
   prismatic fingers so a single actuator drives a symmetric grip.
2. **Perception.** The controller never reads privileged state directly. Cube
   poses come from `framepos` sensors, bin poses from named sites, and grasp
   confirmation from two `touch` sensors on the finger pads.
3. **Inverse kinematics.** `controller.py` implements damped least-squares
   differential IK on the analytic site Jacobian (`mj_jacSite`). Position and
   orientation residuals are stacked into one 6-vector, with the orientation
   term pulling the tool axis to straight down so top-down grasps stay stable.
   The solver iterates on a scratch `MjData`, so the simulated state is never
   disturbed by planning.
4. **Task execution.** `task.py` turns the live scene into an ordered list of
   Cartesian waypoints and runs them through a state machine. Set-points are
   slew-limited to a maximum joint speed, which keeps the motion smooth and
   avoids the actuator step response throwing the cube out of the gripper.
5. **Scoring.** At the end of an episode the code checks each cube against its
   bin and prints a machine-readable JSON summary.

## Core features

- Fully procedural MJCF: bench, 5-DoF arm, coupled parallel-jaw gripper, three
  bins and three cubes, with two scene cameras and a wrist camera.
- Damped least-squares differential IK with joint-limit clamping and a
  configurable orientation weight.
- Sensor-driven waypoint state machine with per-waypoint tolerances, hold times
  and timeouts, plus a readable event log.
- Domain randomisation (`--randomize`) that samples non-overlapping cube poses
  and orientations from a seeded RNG.
- Data collection (`--record-data`) that writes time, phase label, joint state,
  end-effector pose, gripper command and contact forces to JSON.
- Video export (`--record`) through the offscreen `mujoco.Renderer`.

## Highlights

- No external assets. `pip install -r requirements.txt` and one command is the
  entire setup, on any platform, CPU only.
- The same controller drives the viewer, the video recording and the data
  collection modes, so the demo video is a faithful recording of the code that
  is being judged.
- Grasp success is observable from the touch sensors rather than assumed, which
  makes failure cases easy to diagnose in the logs.

## Current limitations

- The waypoint plan is computed once at the start of an episode; the robot does
  not re-plan if a cube is knocked over during the run.
- Grasps are always top-down with a heuristic yaw, so a cube resting on an edge
  can be missed.
- Only a 5-DoF arm is modelled, so orientation tracking is a least-squares
  compromise rather than an exact solution.
- There is no learned policy yet; the controller is fully scripted.

## Future improvements

- Close the loop by re-planning from the cube sensors after every release.
- Add a wrist-camera pipeline so cube colour and pose are estimated from pixels.
- Use the collected trajectories to train a behaviour-cloning policy and compare
  it against the scripted baseline.
- Extend the bench to stacked shelves so the task also needs collision-aware
  motion planning.

## How to run

```bash
cd submissions/shelf-sort-bot
python3 -m pip install -r requirements.txt

# 1. Validate the model (prints a structural summary, no rendering)
python run_demo.py --check

# 2. Interactive viewer
python run_demo.py

# 3. Produce the demo video from the submitted code
python run_demo.py --record demo.mp4 --camera overview --duration 90

# 4. Collect a small randomised data set
python run_demo.py --episodes 5 --randomize --headless --record-data runs/
```

Useful flags: `--camera front|overview|wrist_cam`, `--seed`, `--fps`,
`--width/--height`, `--quiet`. Run `python run_demo.py --help` for the full list.

### Controls

The demo is autonomous, so no input is required. Inside the MuJoCo viewer the
standard bindings apply: left-drag to orbit, right-drag to pan, scroll to zoom,
`Tab` for the side panel and `Esc` to quit early.

## Demo video

The video is generated by the submitted code, not edited by hand:

```bash
python run_demo.py --record demo.mp4 --camera overview --duration 90
```

This writes a 1280x720, 30 fps recording of a full episode: simulation startup,
the bench and bin layout, the three pick-and-place cycles and the final scored
state printed to the console. The binary file is kept out of the repository so
the pull request stays lightweight; regenerating it takes a single command on a
CPU-only machine.

## Files

| File | Purpose |
|---|---|
| `scene.xml` | MJCF description of the bench, arm, gripper, bins, cubes, cameras and sensors |
| `controller.py` | Damped least-squares differential IK and actuator helpers |
| `task.py` | Waypoint state machine, event log and episode scoring |
| `run_demo.py` | CLI entry point: model check, viewer, video export, data collection |
| `requirements.txt` | Runtime dependencies |
| `registration.json` | Platform-issued registration UUID and project metadata |

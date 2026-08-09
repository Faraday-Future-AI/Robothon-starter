# Sortify-Bench

**Colour-sorting manipulation and data-collection bench in MuJoCo**

Registration UUID: e4843e59-0fe9-49e5-9b28-18f758f1dae6

## Project name

Sortify-Bench (folder: submissions/sortify-bench)

## Robot platform

A self-contained 6-DoF articulated arm with a parallel-jaw gripper, written from
scratch in MJCF (scene.xml). Everything is built from primitive geoms, so the
scene loads with nothing but MuJoCo and NumPy installed - no meshes, no external
asset packs, no download step. The scene also contains a work table, four 36 mm
cubes (two red, two blue), two translucent sorting bins, an overview camera, a
front camera and a wrist camera.

## Task goal

Clear the table: detect each cube, pick it up and drop it into the bin that
matches its colour. The run is scored automatically - for every cube the code
checks pad contact, whether the cube actually left the table, and whether it
ended up inside the correct bin, then reports a success rate.

## Technical approach

1. **MJCF scene** - a kinematic chain of six hinge joints (yaw, pitch, pitch,
   roll, pitch, roll) plus two prismatic finger joints. Position-servo actuators
   with per-joint kp/kv and force limits, joint damping and armature for a
   stable 2 ms implicitfast integration.
2. **Differential IK** (ik.py) - damped least-squares solution of the 6-D site
   Jacobian obtained from mj_jacSite. Iterates on a scratch MjData, clamps every
   iterate to the MJCF joint limits, supports position-only or full-pose targets,
   and returns the residual so the caller can detect unreachable goals.
3. **Cartesian motion layer** (run_demo.py) - each waypoint is converted to a
   joint target once, then followed with a smooth (C1) ramp, which keeps the
   servo error small and the motion visually clean instead of snapping.
4. **Pick-and-place state machine** - hover, descend, close jaws, lift, traverse
   to the bin drop site, release, retreat. Every stage is labelled in the log so
   the resulting dataset is directly usable for imitation learning.
5. **Grasp verification** - touch sensors on both finger pads plus a lift check
   on the cube body, so failures are reported rather than silently ignored.
6. **Data collection** - a 50 Hz logger records time, qpos, qvel, ctrl,
   end-effector position, both touch channels and the stage id, optionally with
   128x128 wrist-camera frames, into a compressed .npz plus a JSON metadata file.
7. **Teleoperation** (teleop.py) - the same IK controller driven from the
   keyboard through the MuJoCo passive viewer, so human demonstrations can be
   recorded in the identical scene.

## Core features

- Zero-asset, single-file MJCF scene that runs anywhere MuJoCo runs
- Damped least-squares IK with joint-limit clamping and residual reporting
- Autonomous four-cube colour-sorting state machine with automatic scoring
- Touch-sensor based grasp verification and per-pick success reporting
- 50 Hz trajectory/observation logger with optional wrist-camera images
- Keyboard teleoperation mode that records human demonstrations
- Off-screen MP4 recording from any of the three scene cameras
- Domain randomisation of cube poses for multi-episode data collection

## Highlights

- The autonomous policy, the teleoperation interface and the data recorder all
  share one controller and one scene, so demonstrations and rollouts land in the
  same observation/action space.
- Success is measured inside the simulator (contact, lift, in-bin test) instead
  of being asserted in the README.
- Reproducibility first: two dependencies for the core demo, one command to run,
  fixed random seed, deterministic keyframe start state.

## How to run

Install (Python 3.9+):

    cd submissions/sortify-bench
    python3 -m pip install -r requirements.txt

Autonomous sorting run, headless, writing the demo video and one dataset episode:

    python run_demo.py --video media/demo.mp4 --dataset data

Watch it live in the MuJoCo viewer:

    python run_demo.py --viewer --realtime

Collect three randomised episodes with wrist-camera frames:

    python run_demo.py --episodes 3 --randomise --dataset data --images

Keyboard teleoperation (optionally recording the demonstration):

    python teleop.py --record data/teleop.npz

Teleop controls: W/S = +X/-X, A/D = +Y/-Y, Q/E = +Z/-Z, Z/C = wrist yaw,
space = toggle gripper, R = reset, P = print target.

Inspect the scene only:

    python -m mujoco.viewer --mjcf=scene.xml

Outputs: media/demo.mp4 (video), data/episode_00.npz plus
data/episode_00_meta.json (trajectories and observations), data/summary.json
(per-episode success report). The console prints one line per cube with the
contact / lifted / placed flags.

## Demo video

The recorder is part of the submitted code: running

    python run_demo.py --video media/demo.mp4

renders the whole episode from the overview camera (1280x720, 30 fps, about
60-90 s) and writes media/demo.mp4. Use --camera wrist_cam or --camera front for
the alternative viewpoints. The MP4 is generated locally rather than committed,
so the repository stays free of large binaries; the reviewer command above
reproduces it end to end.

## Current limitations

- Perception is state-based: cube poses are read from the simulator instead of
  being estimated from the camera images, so the wrist frames are recorded for
  learning but not yet closed into the control loop.
- Grasping assumes an upright cube on a flat table; toppled or stacked cubes are
  not re-planned.
- The motion layer plans point-to-point in joint space after IK and has no
  obstacle avoidance, so very large bin offsets could sweep through the bin walls.
- Gripper stiffness and friction are tuned for the 36 mm cubes only.

## Future improvements

- Close the loop with the wrist camera (colour segmentation, then a learned
  policy trained on the recorded episodes).
- Add a collision-aware planner and a compliant impedance mode for contact-rich
  stages.
- Extend the bench with a dexterous hand, deformable payloads and multi-object
  clutter, plus a scripted curriculum for long-horizon tidying tasks.
- Export the dataset in an interchange format (LeRobot / RLDS) for direct
  training pipelines.

## Files

| File | Purpose |
| --- | --- |
| scene.xml | Full MJCF scene: arm, gripper, table, cubes, bins, cameras, sensors |
| ik.py | Damped least-squares differential IK solver |
| run_demo.py | Autonomous sorting state machine, video recorder, dataset logger |
| teleop.py | Keyboard teleoperation and demonstration recording |
| registration.json | Robothon registration UUID and project metadata |
| requirements.txt | Python dependencies |

## AI tools used

Built with an AI coding agent (Claude) driving the design, the MJCF model and the
control code.

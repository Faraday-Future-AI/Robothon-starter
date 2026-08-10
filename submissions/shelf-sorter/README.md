# ShelfSorter - Long-Horizon Parcel Sorting in MuJoCo

**Registration UUID: 57812f6a-6ae0-42d2-9720-2e20e2080828**

| | |
|---|---|
| Project name | ShelfSorter |
| Track | Long-horizon tasks |
| Robot platform | Custom 6-DoF serial arm with a parallel-jaw gripper (pure MJCF, no external meshes) |
| Physics engine | MuJoCo (MJCF, elliptic friction cone, touch / force / torque / rangefinder sensors) |
| AI tool used | Claude |
| Entry points | `run_demo.py` (autonomous) and `run_teleop.py` (interactive) |

## Task goal

Three colour-coded parcels arrive on the in-feed strip of a workbench in a
randomised pose. The robot has to sort every parcel into the bin that matches
its colour. Completing the episode requires twenty-four consecutive
contact-rich stages - eight per parcel - and a single failed grasp cascades into
a failed episode, which is what makes this a genuine long-horizon problem rather
than a sequence of independent pick-and-place demos.

An episode counts as solved only when all three parcels are inside their own bin
at the end of the run. The success predicate is evaluated from the simulator
state, not from the planner belief, so a dropped parcel is always reported as a
failure.

## Technical approach

The control stack has three layers and both entry points share all of them.

The **scene layer** is a single self-contained MJCF file. Every body is built
from primitives, which keeps the model readable, makes the repository light and
guarantees that the scene loads on any platform right after
`pip install mujoco`. The model exercises a broad slice of MJCF: default
classes, an elliptic friction cone with noslip refinement, per-geom `solimp` and
`solref` tuning for the compliant finger pads, position actuators with explicit
force limits, a keyframe for the home pose, three fixed cameras plus a wrist
camera, and a sensor suite covering joint positions and velocities, both finger
touch pads, a wrist force/torque pair, a rangefinder and frame sensors for the
tool and the parcels.

The **kinematics layer** is a damped least-squares differential IK solver. It
runs on a private scratch `MjData` so the live simulation is never disturbed,
clamps every iteration to the joint limits, limits the step length to stay
stable near singularities, and weights position against orientation so that the
tool stays vertical while the arm stretches for the far end of the strip.

The **task layer** is a finite-state machine. Each parcel expands into
approach, descend, close, lift, transfer, place, release and retreat. The
approach and descend stages re-read the live parcel pose on every control tick,
so the plan is closed-loop with respect to the randomised layout, and the grasp
yaw is derived from the parcel orientation folded into the ninety degree
symmetry of a cube. Every stage carries a hold time and a timeout, which bounds
the episode in wall-clock terms and keeps the rendered video reproducible.

## Core features

The autonomous run, the demo video and the machine-learning dataset are all
produced by one command, so there is no manual editing step between the code and
the deliverables. The video is rendered offscreen from the cinematic camera with
the wrist camera composited into the corner as a picture-in-picture inset, which
makes the grasp phase legible without a second recording pass.

The dataset writer emits JSON Lines: a header record with the episode metadata
followed by one record per control tick containing the joint state, the tool
pose and twist, the gripper width, both touch readings, the wrist force/torque
pair, the rangefinder value, the parcel positions, the active planner stage and
the commanded action. Optional wrist-camera RGB frames can be dumped alongside
it for vision-based learning.

Teleoperation reuses the same IK, so an operator can jog the tool in Cartesian
space, hand control back to the planner with a single key, and reset the episode
without restarting the process.

## Repository layout

```text
submissions/shelf-sorter/
  README.md                  project write-up (this file)
  registration.json          participant UUID and project metadata
  requirements.txt           pinned minimum dependency versions
  run_demo.py                autonomous episode: video + dataset + report
  run_teleop.py              interactive keyboard teleoperation
  scenes/
    shelf_sorter.xml         the complete MJCF model
  shelf_sorter/
    __init__.py              package entry point
    env.py                   environment wrapper, sensors, task predicates
    ik.py                    damped least-squares inverse kinematics
    planner.py               long-horizon finite-state machine
    recorder.py              video writer and dataset writer
```

## How to run

Install the dependencies (Python 3.10 or newer, CPU only):

```bash
cd submissions/shelf-sorter
python -m pip install -r requirements.txt
```

Run the autonomous episode and produce every deliverable:

```bash
python run_demo.py
```

This writes `media/demo.mp4`, `data/episode.jsonl` and `data/report.json`, and
prints the number of parcels sorted. On a headless machine, or when only the
dataset is wanted, disable rendering:

```bash
python run_demo.py --no-video
```

Generate a larger dataset over randomised layouts:

```bash
python run_demo.py --episodes 20 --no-video --dataset data/train.jsonl --report data/train_report.json
```

Useful flags: `--seed` for the layout seed, `--camera` to choose between
cinematic, front, topdown and wrist_cam, `--fps`, `--width` and `--height` for the
video, `--order` to change the sorting order, `--images` to dump wrist-camera
frames, and `--no-randomise` for a fixed layout.

Drive the arm yourself:

```bash
python run_teleop.py
```

| Key | Action |
|---|---|
| W / S | move the tool along +X / -X |
| A / D | move the tool along +Y / -Y |
| R / F | move the tool up / down |
| Q / E | rotate the tool yaw |
| SPACE | toggle the gripper |
| TAB | hand over to the autonomous planner |
| BACKSPACE | reset the episode |

## Demo video

The demo video is produced by the submitted code itself, not by an external
screen recorder. Running

```bash
python run_demo.py --seed 0 --fps 30
```

renders `media/demo.mp4`: simulation startup from the home keyframe, the bench
with the three parcels and the three bins, the full sorting sequence with the
wrist camera inset during each grasp, and the final state with every parcel in
its bin. With the default settings the clip lands inside the requested one to
three minute window. The file is intentionally not committed so that the
repository stays lightweight and so that judges can regenerate it from the exact
code being scored; the run is deterministic for a fixed seed.

## Dataset format

```text
line 0 : {"type": "shelf_sorter_episode", "metadata": {"seed": 0, "order": "red,green,blue"}}
line n : {"step": n, "stage": "descend:red", "time": [...], "arm_qpos": [...],
          "arm_qvel": [...], "ee_pos": [...], "ee_quat": [...], "ee_linvel": [...],
          "gripper_width": [...], "touch": [...], "wrist_force": [...],
          "wrist_torque": [...], "gripper_range": [...], "ctrl": [...],
          "parcel_red": [...], "parcel_green": [...], "parcel_blue": [...],
          "action": [...]}
```

The stage label makes the stream directly usable for skill segmentation, and the
action field is the actuator command that produced the following observation, so
the file can be replayed as a behaviour-cloning dataset without post-processing.

## Highlights

The whole cell is one readable MJCF file with no binary assets, so a reviewer can
inspect every joint, contact parameter and sensor in a single pass. Autonomy,
teleoperation and data collection sit on one shared control stack rather than
three parallel implementations. Success is measured from simulator state with an
explicit predicate, and the planner reports per-stage events with timings, so a
failed episode can be diagnosed from the report alone.

## Current limitations

Grasping relies on the parcel pose reported by the simulator rather than on
perception, so the wrist camera is currently used for visualisation and dataset
generation only. The gripper is a two-finger parallel jaw, which rules out
in-hand reorientation. Contact parameters were tuned by hand for the cube-shaped
parcels and would need retuning for deformable or irregular objects. The planner
replans stage targets but does not perform collision-aware motion planning
between waypoints, which is acceptable for this uncluttered bench and would not
be for a dense shelf.

## Future improvements

The natural next steps are a vision head that estimates the parcel pose from the
wrist camera so the pipeline becomes perception-driven, a learned residual policy
trained on the generated dataset to replace the hand-tuned grasp offsets, a
multi-finger hand for in-hand reorientation, and a sampling-based planner for
transfers once obstacles are added to the bench.

## AI tools used

The scene, controller, planner and tooling in this submission were designed and
implemented with Claude.

# BinBot Sorter

**A self-contained MuJoCo manipulation cell: a 6-DoF arm sorts coloured cubes into colour-matched bins, with tactile-closed-loop grasping, keyboard teleoperation and an imitation-learning data pipeline.**

Registration UUID: `e4843e59-0fe9-49e5-9b28-18f758f1dae6`

---

## 1. Project summary

| | |
| --- | --- |
| **Project name** | BinBot Sorter |
| **Robot platform** | BinBot-6 - a 6-DoF revolute arm with a coupled parallel gripper, authored from scratch in MJCF |
| **Task goal** | Clear a workbench: find every cube, grasp it, and drop it into the bin that matches its colour |
| **Simulator** | MuJoCo 3.x (`mujoco` Python bindings), 500 Hz physics / 50 Hz control |
| **Assets** | None. Every body is a MuJoCo primitive, so the scene compiles from a single 250-line XML file |
| **Modes** | Autonomous policy, keyboard teleoperation, batch data collection, headless evaluation |

The design goal was **reproducibility first**. Many simulation submissions break on
a reviewer's machine because of missing meshes, URDF path assumptions or GPU-only
rendering. BinBot Sorter has exactly one hard dependency - `mujoco` - and the whole
scene is generated from primitives (boxes, capsules, cylinders, planes), so
`python scripts/evaluate.py` runs on a laptop, a CI container or a headless server
without downloading a single asset.

---

## 2. The scene

```
         topdown cam
              |
   [red bin]  |  [blue bin]          <- two open-topped bins, 0.19 m square
        \     |     /
         \    v    /
   ======= workbench =======         <- 1.2 x 1.04 m bench at z = 0.40 m
        o  o     o  o                <- 4 cubes (2 red, 2 blue), 48 mm
              |
          BinBot-6                   <- arm base at the bench edge
```

### Kinematics

| Joint | Type | Axis | Range (rad) | Role |
| --- | --- | --- | --- | --- |
| `j1_yaw` | hinge | Z | +/- 3.05 | base rotation |
| `j2_pitch` | hinge | Y | +/- 1.95 | shoulder |
| `j3_pitch` | hinge | Y | +/- 2.55 | elbow |
| `j4_pitch` | hinge | Y | +/- 2.25 | wrist pitch |
| `j5_roll` | hinge | Z | +/- 3.00 | tool roll |
| `j6_pitch` | hinge | Y | +/- 1.95 | tool pitch |
| `jf_left` / `jf_right` | slide | +/-Y | 0 - 36 mm | gripper fingers |

The three pitch joints in series let the tool reach a full top-down attitude
(a pi rotation about +Y), which is what the grasp controller asks for.

### MuJoCo features exercised

* **MJCF authoring** - default classes for links, joints, pads, cubes and bin walls; `fromto` capsules; procedural skybox and checker textures.
* **Contact modelling** - `cone="elliptic"` with `impratio=10` and `condim=6` friction pads, which is what makes a two-finger pinch hold a 55 g cube instead of squirting it out.
* **Equality constraint** - the two fingers are mirrored by a `joint` equality (`polycoef="0 1 0 0 0"`), so one actuator drives a symmetric gripper.
* **Contact exclusions** - the wrist/finger pairs are excluded to keep the solver cheap and avoid spurious self-contacts.
* **Actuators** - seven `position` actuators with per-joint `kp` and `forcerange`.
* **Sensors (26 in total)** - `jointpos`, `jointvel`, `actuatorfrc`, two `touch` pads, `framepos`/`framequat` on the tool site, `rangefinder`, `accelerometer`, `gyro`, and a wrist `force`/`torque` pair.
* **Cameras** - `overview` and `front` use `mode="targetbody"` so they always frame the robot; `topdown` is a fixed plan view; `wrist_cam` rides on the tool for the close-up cuts in the demo video.

---

## 3. Technical approach

```
            +---------------------------- SortingPolicy (FSM) ---+
            |  SELECT -> PREGRASP -> DESCEND -> CLOSE -> LIFT    |
            |     ^                     |                  |     |
            |  RETRACT <- RELEASE <- DESCEND_BIN <- TRANSFER     |
            +----------------------------+----------------------+
                                         | Cartesian pose target
                                         v
                             DiffIK  (damped least squares
                             + null-space posture term)
                                         | joint targets
                                         v
                     ArmController (rate-limited)   GripperController
                                         |            (tactile stall)
                                         v
                                    data.ctrl  ->  mj_step
```

**Inverse kinematics** (`binbot/kinematics.py`). A damped-least-squares Jacobian
solver, `dq = J^T (J J^T + lambda^2 I)^-1 e`, with a null-space term that pulls the
redundant elbow towards a nominal posture. Orientation error is computed in the
quaternion tangent space (`mju_quat2Vel` on the relative quaternion) rather than
from Euler angles, so there are no gimbal artefacts near the top-down pose. The
solver iterates on a **private** `MjData` copy, so the same object can be queried
by the policy and the teleop loop without ever perturbing the live simulation.

**Rate-limited joint servo** (`binbot/controller.py`). MuJoCo position actuators are
stiff; commanding a large set-point step in one control tick flings a grasped
cube out of the gripper. `ArmController` therefore slews the commanded set point
at a bounded joint velocity, which is also what makes the recorded trajectories
smooth enough to be useful as demonstrations.

**Tactile grasping** (`GripperController`). Closing is not open-loop. The controller
watches the two `touch` pads and the finger velocity, and declares the grasp
secure only when both pads are loaded *and* the fingers have stalled - then it
stops squeezing. If the pads never load, the policy knows the pinch was empty,
backs off and retries (up to two attempts per cube) instead of carrying air to
the bin.

**Domain randomisation** (`binbot/env.py`). Every reset re-samples cube positions by
rejection sampling with a minimum separation, randomises cube yaw, and perturbs
per-cube sliding friction (+/-18 %) and mass (+/-25 %). The nominal `geom_friction`
and `body_mass` arrays are cached at construction time, so randomisation never
accumulates drift across episodes.

**Cube symmetry** (`SortingPolicy._canonical_yaw`). A cube has 90-degree symmetry, so
a target yaw is folded into `[-45, +45]` degrees. The wrist never travels further
than it has to in order to align the pads with a face.

---

## 4. Core features

1. **Autonomous sorting policy** - a transparent finite state machine where every
   transition is guarded by a measurable condition (Cartesian error, tactile
   contact, finger stall, or a per-state timeout). Nothing is time-scripted, so
   the behaviour adapts to whatever layout the randomiser produces.
2. **Keyboard teleoperation** - `scripts/teleop.py` jogs the tool in Cartesian space
   through the *same* IK and servo stack as the autonomous policy, with a clamped
   workspace box and a live tactile/score readout.
3. **Data-collection pipeline** - `scripts/collect_dataset.py` treats the FSM as a
   scripted expert and writes, per episode, an `.npz` of stacked float32 arrays
   (joint states, tool pose, tactile forces, the full 26-channel sensor vector,
   actions), a human-readable `.jsonl`, and a `.meta.json` - plus a dataset-level
   `index.json` manifest with the success rate.
4. **Headless evaluation** - `scripts/evaluate.py` benchmarks N randomised episodes
   with no rendering at all and reports episode success rate, per-cube sort rate,
   grasp success rate, misplacements, drops and mean episode length.
5. **Cinematic recording** - `VideoRecorder` samples frames on *simulation* time, so
   the clip always plays back at real time, and the demo cuts to `wrist_cam`
   during the descend/close phases.

---

## 5. How to run

```bash
# 1. clone your fork and enter the project
git clone https://github.com/<your-username>/Robothon-starter.git
cd Robothon-starter/submissions/binbot-sorter

# 2. install (Python 3.10+)
python -m pip install -r requirements.txt

# 3. the autonomous demo + video  ->  outputs/binbot_demo.mp4
python scripts/run_demo.py

# 4. a quick, render-free correctness check
python scripts/run_demo.py --no-video --seed 3

# 5. benchmark 20 randomised layouts  ->  outputs/evaluation.json
python scripts/evaluate.py --episodes 20

# 6. build a demonstration dataset  ->  outputs/dataset/
python scripts/collect_dataset.py --episodes 10

# 7. drive it yourself
python scripts/teleop.py
```

On a headless machine export a software/EGL GL backend before rendering:

```bash
MUJOCO_GL=egl python scripts/run_demo.py      # GPU server
MUJOCO_GL=osmesa python scripts/run_demo.py   # pure CPU
```

To inspect the model on its own:

```bash
python -m mujoco.viewer --mjcf=models/binbot_scene.xml
```

### Teleoperation controls

| Key | Action |
| --- | --- |
| `W` / `S` | jog tool +X / -X |
| `A` / `D` | jog tool +Y / -Y |
| `Q` / `E` | jog tool +Z / -Z |
| `Z` / `C` | spin the wrist |
| `SPACE` | toggle the gripper |
| `H` | return to the home posture |
| `R` | reset with a fresh random layout |
| `P` | print pose, tactile forces and score |

---

## 6. Repository layout

```
submissions/binbot-sorter/
├── registration.json          # participant UUID + project metadata
├── requirements.txt
├── README.md
├── models/
│   └── binbot_scene.xml       # the entire cell: arm, gripper, bench, bins, cubes
├── binbot/
│   ├── __init__.py
│   ├── kinematics.py          # damped-least-squares differential IK
│   ├── controller.py          # rate-limited joint servo + tactile gripper
│   ├── env.py                 # reset / step / observe, domain randomisation
│   ├── policy.py              # finite-state autonomous sorting policy
│   └── recorder.py            # MP4 export + trajectory dataset writer
└── scripts/
    ├── run_demo.py            # autonomous demo, records the submission video
    ├── teleop.py              # keyboard Cartesian teleoperation
    ├── collect_dataset.py     # scripted-expert dataset generation
    └── evaluate.py            # headless multi-episode benchmark
```

All scripts add the project root to `sys.path` themselves, so they can be launched
from anywhere. Generated artefacts are written to `outputs/` and are not committed.

---

## 7. Metrics

Run `python scripts/evaluate.py --episodes 20` to reproduce the numbers on your own
machine; it writes `outputs/evaluation.json` containing:

| Metric | Meaning |
| --- | --- |
| `episode_success_rate` | fraction of episodes where all four cubes ended in the correct bin |
| `cube_sort_rate` | fraction of individual cubes correctly sorted |
| `mean_grasp_success_rate` | tactile-confirmed grasps / grasp attempts |
| `total_misplaced` / `total_dropped` | cubes in the wrong bin / knocked off the bench |
| `mean_sim_seconds` | mean simulated episode length |
| `control_hz` | control loop rate derived from the model timestep |

---

## 8. Demo video

The video is produced **by running the submitted code** - no external editing:

```bash
python scripts/run_demo.py --seed 3
# -> outputs/binbot_demo.mp4  (1280x720, 30 fps, ~1-2 min)
```

The clip shows, in order: simulation start-up and the randomised bench; the arm
moving to a pre-grasp pose above the nearest cube; a `wrist_cam` close-up of the
pads closing until both touch sensors load; the lift and transport arc; the
release over the colour-matched bin; and the final state with an empty bench and
four sorted cubes. `run_demo.py` also prints a live state-transition log and
writes `outputs/demo_summary.json`.

---

## 9. Highlights

* **Zero-asset reproducibility.** One XML file, one hard dependency. Nothing to
  download, nothing to unzip, no mesh path to fix.
* **Closed-loop grasping instead of scripted timing.** The gripper knows whether
  it is actually holding something, and the policy reacts when it is not.
* **One control stack, three consumers.** The autonomous policy, the teleop loop
  and the data collector all drive the identical IK + servo path, so a
  demonstration recorded by a human is drawn from the same action distribution as
  one recorded by the expert.
* **Failure-aware metrics.** Success is not just "cube moved": misplacements and
  drops are counted separately, so partial credit cannot hide a broken grasp.
* **Honest randomisation.** Layout, yaw, friction and mass all vary per episode,
  and the evaluation harness reports the spread rather than a single lucky seed.

---

## 10. Current limitations

* **Two-finger gripper.** The pinch gripper cannot do in-hand reorientation or
  multi-finger manipulation, so the "dexterity" dimension is deliberately out of
  scope for this submission.
* **Privileged state.** The policy reads cube poses from `qpos` rather than from the
  cameras. The RGB cameras and the rangefinder are wired up and rendered, but
  perception is not yet in the loop.
* **Top-down grasps only.** Every approach is a vertical pinch; a cube leaning
  against a bin wall is not recoverable.
* **Bounded retries.** After two failed pinches on the same cube the policy gives
  up on it and moves on, which is reported as a partial episode rather than
  retried indefinitely.
* **Cube-shaped objects only.** Grasp width and the pad-centre offset are tuned
  for the 48 mm cubes; other geometry would need a width schedule.
* **Single-arm, static bench.** No conveyor, no moving obstacles, no second arm.

---

## 11. Future improvements

1. **Vision in the loop.** Replace the privileged cube poses with a small
   segmentation head on the `topdown` and `wrist_cam` renders; the dataset writer
   already has a slot for image streams.
2. **Learned residual policy.** Use the collected `.npz` episodes to train a
   behaviour-cloning policy, then run it as a residual on top of the FSM so the
   scripted expert remains the safety fallback.
3. **A real dexterous hand.** Swap the parallel gripper for a multi-finger model
   (LEAP / Shadow) and extend the grasp controller to per-finger tactile
   thresholds and in-hand reorientation.
4. **Richer task grammar.** Stack the cubes by colour, sort by size as well as
   colour, or accept a natural-language goal such as "put only the red ones away".
5. **Throughput and disturbances.** Add a conveyor feeding cubes at a fixed rate
   and score the policy on sustained throughput under external pushes.
6. **Sim-to-sim validation.** Re-run the same policy under different solver
   settings (`pyramidal` vs `elliptic` cones, coarser timesteps) to quantify how
   much of the performance is physics-tuning rather than control.

---

## 12. AI tools used

This project was designed and implemented in collaboration with **Claude**
(Anthropic) acting as the coding agent: scene authoring in MJCF, the IK and
controller implementations, the state machine, and the evaluation and
data-collection harnesses were produced through iterative prompting and review.

---

## 13. Licence and attribution

Submitted to the FFAI Robothon Summer 2026 hackathon under the terms of the
official rules. No third-party meshes, textures or model files are redistributed -
every geometry in `models/binbot_scene.xml` is an original MuJoCo primitive.


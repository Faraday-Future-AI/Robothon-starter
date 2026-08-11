# Long-Horizon Warehouse Tidy

**Registration UUID:** `e8d1a02d-eb2f-405b-a915-f5a11a16de60`

| | |
| --- | --- |
| Participant | Iputrindumvp1 |
| Track | Long-horizon tasks |
| AI tools used | Claude (Claude for Chrome browser agent) - scene and robot design, MJCF authoring, IK / state machine / dataset code, documentation |
| Physics engine | MuJoCo (MJCF only, no meshes, no GPU) |
| Entry point | `python src/run_demo.py` |

## 1. Project summary

A warehouse parcel-sorting cell built entirely in MJCF. A 6-DoF manipulator with a
parallel-jaw gripper clears a workbench: three parcels are located, grasped one by one,
carried across the cell and dropped into the colour-matched sorting bin. One run chains
21 motion phases (7 per parcel) into a single long-horizon episode and finishes with a
machine-checkable success report.

The whole project is primitive-only MJCF plus NumPy, so it installs in one line, runs on
CPU on every platform, and needs no external assets or downloads.

## 2. Robot platform

| Part | Implementation |
| --- | --- |
| Arm | 6 revolute joints - `shoulder_pan`, `shoulder_lift`, `elbow`, `wrist_1`, `wrist_2`, `wrist_3` - with per-class `armature`, `damping` and `frictionloss` |
| Gripper | two prismatic jaws mechanically coupled by an `equality/joint` constraint, so a single control channel drives both fingers |
| Contacts | high-friction jaw pads with `condim="4"` and tuned `solimp` / `solref` for a stable pinch grasp |
| Actuators | 7 force-limited `position` actuators (kp / kv inherited from default classes) |
| Sensors | `framepos`, `framequat`, `framelinvel` on the tool site, wrist `force` + `torque`, two fingertip `touch` pads, `jointpos`, `actuatorfrc` |
| Cameras | `overview`, `front` and a wrist-mounted `wrist_cam` |
| Scene | bench with legs, three open-top bins (floor + 4 walls each), three free-floating parcels, textured floor, two directional lights |

The robot lives in `assets/tidy_arm.xml` and is pulled into `assets/scene.xml` with
`<include>`, so the manipulator can be reused in other scenes unchanged.

## 3. Task goal

Starting from a home pose, deliver every parcel into the bin of its own colour without
dropping it, then return home. A parcel counts as delivered when its centre is inside the
bin footprint and below the bin rim - checked in `TidyEnv.parcel_in_bin`, not by eye.

## 4. Technical approach

1. **Differential IK (`src/kinematics.py`).** A damped-least-squares Newton step on the
   full 6-D task error of the tool site. The orientation error is computed the MuJoCo way
   (`mju_mat2Quat` -> `mju_negQuat` -> `mju_mulQuat` -> `mju_quat2Vel`), which keeps the
   jaws vertical during the whole approach. All iterations run on a scratch `MjData`, so
   solving IK never disturbs the simulated state and the robot is never teleported.
2. **Grasp-yaw selection.** A cube is symmetric every 90 degrees, so
   `nearest_grasp_yaw` picks the parcel face that needs the smallest wrist rotation
   relative to the radial approach direction.
3. **Motion primitives (`src/tidy_env.py`).** Every motion is a smoothstep interpolation
   between joint setpoints pushed to the position actuators at 50 Hz, giving zero velocity
   at both ends of each segment. Nothing bypasses the actuators.
4. **Long-horizon state machine (`src/task.py`).** Per parcel:
   `approach -> descend -> grasp -> lift -> transfer -> release -> retreat`. The parcel pose
   is re-read before the descend phase, and a failed grasp (no fingertip force, or the
   parcel never leaves the bench) triggers one automatic re-grasp attempt.
5. **Geometry detail that matters.** The jaw pads are 84 mm long while a parcel is 26 mm
   tall, so the grasp pose is raised by `GRASP_Z_OFFSET` (18 mm). The fingertips stay clear
   of the bench instead of digging into it - the kind of detail that decides whether a
   simulated grasp is real or a physics artefact.
6. **Observability.** Each control step is logged with its phase label, joint state, action,
   tool pose, jaw opening, fingertip forces, wrist wrench and all parcel positions.

## 5. Core features

* One-line install, CPU-only, no mesh or dataset downloads.
* Autonomy and teleoperation share the same IK tracker and the same actuators.
* Deterministic replay via `--seed`, plus domain randomisation of the parcel layout.
* Success metric evaluated from simulator state; `run_demo.py` exits non-zero on failure,
  so it can be used directly as a regression test.
* Dataset collector that writes phase-labelled JSONL episodes and a schema-documented
  `manifest.json`.

## 6. How to run

```bash
# from the repository root
python -m pip install -r submissions/long-horizon-warehouse-tidy/requirements.txt
cd submissions/long-horizon-warehouse-tidy

# 1) autonomous demo, fixed layout (writes output/trajectory.jsonl + output/report.json)
python src/run_demo.py

# 2) randomised layout
python src/run_demo.py --randomize --seed 7

# 3) record the demo video (needs imageio-ffmpeg; use MUJOCO_GL=egl or osmesa if headless)
python src/run_demo.py --video media/demo.mp4 --camera overview

# 4) interactive teleoperation in the MuJoCo viewer
python src/teleop.py

# 5) collect a dataset of 10 randomised episodes
python src/collect_dataset.py --episodes 10 --out output/dataset
```

All paths are resolved relative to the project folder, so the scripts work from any
working directory.

### Teleoperation controls

| Key | Action |
| --- | --- |
| `W` / `S` | move the tool along +x / -x |
| `A` / `D` | move the tool along +y / -y |
| `R` / `F` | move the tool up / down |
| `Q` / `E` | rotate the jaws around the vertical axis |
| `SPACE` | toggle the gripper |
| `G` | hand over to the autonomous controller for the nearest parcel |
| `H` | return to the home pose |
| `X` | reset the cell with a new random layout |
| `L` | print the current tool pose |

### Useful flags

| Flag | Meaning |
| --- | --- |
| `--randomize` / `--seed N` | randomise the parcel layout, reproducibly |
| `--video PATH` | render an mp4 of the run |
| `--camera NAME` | camera used for the video: `overview`, `front` or `wrist_cam` |
| `--control-hz`, `--fps` | control rate and video frame rate |
| `--log none`, `--report none` | disable file outputs |

## 7. Outputs

| File | Content |
| --- | --- |
| `output/trajectory.jsonl` | one JSON object per control step (state, action, sensors, phase) |
| `output/report.json` | per-parcel result: attempts, fingertip forces, IK residuals, delivered flag |
| `output/dataset/episode_XXX.jsonl` | phase-labelled episode trajectories |
| `output/dataset/manifest.json` | aggregate statistics, field schema, MuJoCo / Python versions |

## 8. Demo video

The video is produced by the submitted code itself:

```bash
python src/run_demo.py --video media/demo.mp4 --camera overview
```

It shows the simulation starting from the home pose, the bench and bin layout, the three
pick-carry-drop cycles with the phase log printed in the terminal, and the final state with
all parcels sorted. See `media/README.md` for the exact recording recipe and the current
status of the file.

## 9. Current limitations

* Object poses are read from the simulator state; there is no perception stack yet, even
  though a wrist camera is already mounted.
* Cartesian waypoints are straight-line segments - there is no collision-aware planner, so
  a much denser scene could require manual waypoints.
* The IK is local: unreachable targets clip at the joint limits and are reported as a
  residual instead of raising an error.
* Only one parcel geometry (26 mm cube) and one grasp strategy (top-down pinch).
* Offscreen rendering needs a working GL context (`MUJOCO_GL=egl` or `osmesa` on headless
  machines).

## 10. Future improvements

* Close the loop with the wrist camera: segment the parcels, estimate poses, and drop the
  privileged state access.
* Train a phase-conditioned policy on the collected dataset and compare it against the
  scripted state machine using the same success metric.
* Add clutter, stacked parcels and mass / friction randomisation to stress the grasp.
* Extend the teleoperation layer with a `mocap` body so gamepad and VR devices can drive
  the same IK tracker.

## 11. Layout

```text
submissions/long-horizon-warehouse-tidy/
  assets/
    tidy_arm.xml        6-DoF arm + coupled parallel-jaw gripper, sensors, actuators
    scene.xml           bench, parcels, bins, lights, cameras (includes tidy_arm.xml)
  src/
    kinematics.py       damped-least-squares 6-D IK, grasp-yaw helpers
    tidy_env.py         model loading, motion primitives, logging, rendering
    task.py             long-horizon pick / carry / sort state machine
    run_demo.py         CLI entry point for the full demo
    teleop.py           keyboard teleoperation in the MuJoCo viewer
    collect_dataset.py  randomised episode collection + manifest
  media/README.md       how the demo video is recorded
  registration.json     participant UUID and project metadata
  requirements.txt      mujoco, numpy, imageio (video only)
```

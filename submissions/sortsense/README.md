# SortSense - Tactile Mass-Sorting Cell

**Robothon 2026 submission** - a MuJoCo cell in which a 6-DoF arm has to sort
parcels that are *impossible to tell apart by looking at them*.

Registration UUID: `ed22fe11-5d47-4707-9027-4131db6e79ab`

| | |
|---|---|
| Robot platform | 6-DoF revolute arm + compliant parallel-jaw gripper, written from scratch in MJCF |
| Task goal | Sort four visually identical parcels into a LIGHT bin and a HEAVY bin |
| Key sensor | Wrist force/torque sensor (plus two fingertip touch pads and a palm rangefinder) |
| Control | Damped least-squares Cartesian IK + pick/weigh/classify/place state machine, and a keyboard teleoperation mode on the same stack |
| Extras | Domain randomisation, JSONL + RGB-D dataset recorder, offscreen video recorder with HUD |

---

## 1. Why this task

Most pick-and-place demos give the robot a colour or a shape to key off, so the
"perception" is decorative: the answer is already in the first camera frame.
Here all four parcels use the **same geometry and the same material**, and only
their mass differs. No camera, however good, can separate them.

The robot therefore has to *act in order to perceive*: grasp the parcel, lift it,
carry it to a fixed weighing pose and read the wrist force/torque sensor. That is
a small but genuine instance of interactive perception, and it exercises the parts
of MuJoCo that a purely visual demo never touches - contact friction, joint
transmission forces, sensor noise from a settling arm.

This mirrors a real recycling or parcel-hub problem: identical cartons, contents
unknown, sortation decided by weight.

## 2. Quick start

```bash
cd submissions/sortsense
python3 -m pip install -r requirements.txt

python run_autonomous.py             # headless sort, prints a metrics table
python record_demo.py                # writes outputs/sortsense_demo.mp4
python run_teleop.py                 # interactive viewer, keyboard control
python collect_dataset.py --episodes 5
```

CPU only, no GPU, no external assets - the whole scene is one 300-line MJCF file.
Everything was tested with MuJoCo 3.x on Python 3.10+.

### Entry points

| Command | What it does |
|---|---|
| `run_autonomous.py` | Runs the full sorting episode headlessly and prints per-parcel true mass, estimated mass, error, verdict and placement result. `--episodes N --randomize` for a small benchmark, `--json out.json` to save it. |
| `record_demo.py` | Same controller, but a `mujoco.Renderer` hook streams every 66th physics step into an mp4 with a live HUD. Default: 2 episodes, ~100 s at 30 fps. `--camera wrist`, `--show-contacts`, `--speed`. |
| `run_teleop.py` | Native MuJoCo viewer. The keyboard drives a Cartesian target that is solved by the *same* IK used by the autonomous controller. |
| `collect_dataset.py` | Writes demonstration episodes as `steps.jsonl` (100 Hz observations + actions) with optional synchronised RGB and depth tensors. |

### Teleoperation keys

| Key | Action | Key | Action |
|---|---|---|---|
| `W` / `S` | tool +x / -x | `SPACE` | toggle gripper |
| `A` / `D` | tool +y / -y | `G` | tare, then weigh what is held |
| `Q` / `E` | tool up / down | `H` | go to home posture |
| `Z` / `C` | rotate the jaws | `X` | reset with new hidden masses |
| `P` | print sensor state | `ESC` | quit |

## 3. Demo video

```bash
python record_demo.py                       # outputs/sortsense_demo.mp4 (+ .json metrics)
python record_demo.py --camera wrist        # gripper point of view
python record_demo.py --show-contacts       # MuJoCo contact points and force arrows
```

The video is produced *by the submitted code*: `VideoRecorder` is registered as a
simulation hook, so each frame is rendered from the live `MjData` while the
controller runs. Nothing is edited afterwards. The HUD shows the simulation clock,
the current state-machine phase, the jaw gap, both tactile readings, the raw wrist
force and the mass estimate with its LIGHT/HEAVY verdict, so a reviewer can check
the decision as it happens. Episode 0 uses the masses in `scene.xml`; episode 1
randomises them, which is why the two runs choose different bins.

The mp4 is generated on the fly rather than committed, to keep the pull request
diff reviewable. Running the command above reproduces it in about a minute.

## 4. The MuJoCo model

Everything lives in `scene.xml` - one self-contained MJCF file, no meshes, so it
loads identically on Linux, macOS and Windows.

### Kinematic chain

```
base_link (bolted to the table at z = 0.40)
 - joint1  hinge z    base yaw          range +-3.0 rad
 - joint2  hinge y    shoulder pitch    -1.6 .. 2.6
 - joint3  hinge y    elbow pitch       -0.2 .. 2.7
 - joint4  hinge z    forearm roll      +-3.0
 - joint5  hinge y    wrist pitch       +-2.2
 - joint6  hinge z    tool roll         +-3.0
     tool_link: palm + site "tcp" (tool centre point) + site "ft_site"
       finger_left_joint   slide +y   0.012 .. 0.052 m
       finger_right_joint  slide -y   0.012 .. 0.052 m
```

Eight `position` actuators (three default classes: `arm_act`, `wrist_act`,
`finger_act`) drive the joints; `gravcomp="1"` on the arm bodies removes static
droop so the wrist sensor sees the payload rather than the arm.

### Contacts

The structural links are render-only (`contype=0`). The geoms that actually take
part in the physics are the palm, the two jaws, the table top, the four bin
bodies, the floor and the parcels, with `cone="elliptic"` and `impratio="10"` for
well-behaved friction during the grasp. Finger/finger contact is removed with an
explicit `<contact><exclude>`. This keeps the interesting collisions and drops the
self-collision noise of a serial arm.

### Sensors

| Sensor | Count | Used for |
|---|---|---|
| `jointpos`, `jointvel` | 8 + 6 | proprioception, dataset |
| `actuatorfrc` | 4 | effort logging |
| `force` + `torque` at `ft_site` | 2 | **mass estimation** |
| `touch` on both jaw pads | 2 | grasp confirmation |
| `rangefinder` on the palm | 1 | height above the table |
| `framepos`, `framequat`, `framelinvel` of `tcp` | 3 | Cartesian state |
| cameras `overview`, `front`, `wrist` | 3 | video, RGB-D dataset |

### Scene

A work table, two bins (blue = LIGHT, orange = HEAVY) each with a status lamp whose
`geom_rgba` is driven at run time by the controller, and four free-joint parcels of
44 mm side. `--randomize` re-draws the hidden masses (two light in 40-120 g, two
heavy in 280-480 g, order shuffled) and jitters parcel position and yaw.

## 5. Control stack

### 5.1 Cartesian IK (`sortsense/kinematics.py`)

Rather than hand-deriving an analytic solution, `DifferentialIK` iterates on
MuJoCo's own site Jacobian:

1. `mj_kinematics` + `mj_comPos` on a scratch `MjData`, so the live simulation is
   never disturbed;
2. position error plus an orientation error from `mju_subQuat`-style quaternion
   math (`mju_mat2Quat`, `mju_negQuat`, `mju_mulQuat`, `mju_quat2Vel`);
3. a damped least-squares step `dq = Jᵀ (J Jᵀ + λ²I)⁻¹ e`;
4. a null-space term `(I - J⁺J) k (q_rest - q)` that keeps the elbow in a sane
   posture;
5. step clamping and joint-limit clipping.

Because nothing is hard-coded, changing a link length in `scene.xml` needs no code
change at all.

### 5.2 Sorting state machine (`sortsense/task.py`)

```
tare  ->  for each parcel:  approach  ->  descend  ->  close jaws
      ->  lift  ->  travel to the weighing pose  ->  average the wrist force
      ->  classify  ->  transfer to the matching bin  ->  release  ->  retreat
```

The jaws are deliberately aligned across the pick row (`GRASP_YAW = pi/2`) so the
open gripper never disturbs the neighbouring parcels.

### 5.3 Mass estimation

The tare is measured with an empty, closed gripper **at exactly the weighing
pose**, then every parcel is weighed at that same pose:

```
m = ( |F_wrist|_loaded - |F_wrist|_tare ) / g
```

Taking the tare at an identical configuration cancels the arm's own weight, the
gripper mass and the sensor's sign convention; the squeeze forces of the two jaws
are internal to the gripper subtree and cancel as well. Both readings are averaged
over a 0.5 s window after a 0.4 s settle, which is what keeps the estimate stable
enough to sit far away from the 200 g decision boundary.

`run_autonomous.py` prints the resulting table (true mass, estimate, error,
verdict, placement) and returns a non-zero exit code if anything was misclassified
or missed the bin, so it doubles as a regression test.

## 6. Dataset format

`collect_dataset.py` produces one folder per episode:

```
outputs/dataset/ep_000/meta.json     model, timestep, control rate, hidden masses
outputs/dataset/ep_000/steps.jsonl   one JSON object per logged step
outputs/dataset/ep_000/result.json   per-parcel outcome and episode metrics
outputs/dataset/ep_000/frames.npz    optional rgb (N,H,W,3) uint8 + depth (N,H,W)
```

Each JSONL record holds the timestamp, the phase label, joint positions and
velocities, the position-actuator commands, TCP pose and twist, wrist force and
torque, both tactile readings and the rangefinder value - i.e. an
observation/action pair that can be fed to a behaviour-cloning baseline as is.

## 7. Layout

```
submissions/sortsense/
  scene.xml               complete MJCF cell (arm, gripper, bins, parcels, sensors)
  requirements.txt        mujoco, numpy, imageio[ffmpeg], Pillow (optional)
  run_autonomous.py       headless sorting run + metrics
  record_demo.py          demo video renderer
  run_teleop.py           keyboard teleoperation in the native viewer
  collect_dataset.py      demonstration dataset generator
  registration.json       Robothon registration UUID and project metadata
  sortsense/
    __init__.py           public API
    kinematics.py         damped least-squares Cartesian IK
    cell.py               model/data wrapper, motion primitives, randomisation
    task.py               pick / weigh / classify / place state machine
    dataset.py            JSONL + RGB-D episode logger
    recording.py          offscreen video recorder with HUD
```

## 8. Highlights

- The task cannot be solved by perception alone: the robot must interact to learn
  the property it is sorting on.
- A wrist force/torque sensor is used as a real instrument, with an explicit tare
  procedure, an averaging window and a stated decision boundary.
- One control stack serves both autonomy and teleoperation; the IK is generic
  MuJoCo Jacobian work rather than geometry hard-coded for these link lengths.
- Recording and logging are simulation hooks, so the controller has no idea
  whether it is being filmed or recorded into a dataset.
- Deterministic by default, randomisable with one flag, and the runner returns a
  meaningful exit code.

## 9. Current limitations

- The parallel-jaw gripper is two sliding jaws with tactile pads, not a dexterous
  multi-finger hand, so in-hand manipulation is out of scope.
- Structural arm links do not collide, so the planner is free to move through
  poses a real arm would have to avoid.
- Weighing needs the arm to come to rest, which costs about 0.9 s per parcel; a
  dynamic estimator using `qfrc_actuator` would remove that pause.
- Grasping assumes the parcel top is reachable from above; toppled parcels are not
  recovered.

## 10. Future work

- Estimate mass *during* the lift by regressing on the wrist force history, and
  publish the confidence interval.
- Add a third "unknown" bin and abstain when the estimate lands near the boundary.
- Swap the jaws for a multi-finger hand and infer stiffness as well as mass.
- Train a behaviour-cloning policy on `collect_dataset.py` output and compare it
  with the scripted controller under the same randomisation.

## 11. Tools

Built with an AI coding agent (Claude) driving the design, the MJCF and the Python
control stack. Physics, rendering and the viewer are all MuJoCo; no other
simulator or external asset pack is used.

# FF Master × PrecisionCutBench

> **FF Master humanoid robot — complete chef workflow: 15-DOF physics grip · closed-loop grip servo · sensor-adaptive dual cut · quarter served to garnished plate**

**100% success rate across all 8 episodes.** Avg first-cut time: **2.12 s (σ = 18 ms)**. The right arm executes a
17-phase sequence: cut the whole watermelon in half, reposition, cut a half into quarters, then
sweep a quarter to the serving plate with garnish — a complete kitchen workflow in one episode.
Both cuts use the same sensor-adaptive controller (APPROACH → ALIGN → CONTACT → SLICE → RETRACT).
The five-finger hand features **3 hinge joints per finger** (MCP + PIP + DIP) with a biomimetic
rolling closure and **real finger–handle contact physics**: knife compliance (1-DOF slide joint), per-finger
grip-force sensors on proximal phalanges, and a closed-loop servo that adjusts grip continuously from tactile feedback.
8 episodes are run per demo with **continuously sampled random WM positions** (seeded RNG, dx∈[−4.5,0]cm, dy∈[0.5,2.5]cm).

| | |
|---|---|
| **Competition** | Robothon 2026 |
| **AI tool** | Claude Code |
| **Engine** | MuJoCo 3.x — no GPU, no ROS, no Gymnasium |
| **Robot** | FF Master humanoid (34 DoF total, freejoint pelvis) |
| **Task** | Watermelon quartering + plate serving |

---

## Submission summary

| Rubric criterion | What this submission delivers |
|---|---|
| **Reproducibility** | `pip install -r requirements.txt` + one command renders the full demo video; **8/8 success (100%), avg cut t = 2.12 s, σ = 18 ms** with continuously sampled random WM positions (seeded RNG, dx∈[−4.5,0]cm, dy∈[0.5,2.5]cm); `run_summary.json` always saved |
| **MuJoCo depth** | MJCF scene; 30 position actuators (15 finger joints); **10 sensors of 7 types** (`touch`/`velocimeter`/`accelerometer`/`gyro`/`framequat`/`framelinvel`/`framepos`); **5 proximal-phalanx grip-force sensors** (`gh_touch_*`); **knife compliance joint** (`knife_slide_z`, 1-DOF slide); weld equality constraints; runtime `eq_data` + `geom_rgba` + `geom_pos` + `geom_contype` mutation; `mj_contactForce`; dual-camera offscreen renderer (main + overhead inset) |
| **Task design** | Real-world kitchen workflow: whole → halves → quarters → plate; 17 distinct control phases; sensor-triggered cuts (not fixed-time); watermelon geometry with anatomical layers (skin, pith, flesh, seeds); force-scaled ballistic juice spray (velocity ∝ mj_contactForce, gravity-integrated) |
| **Control** | **Teleoperation** (`scripts/teleop_robot.py`): WASD/QE keyboard drives 5 right-arm joints in real time; `TAB` toggles auto ↔ manual; `SPACE` force-triggers cut. **Autonomous** 17-phase sensor-adaptive controller; **work-integral cut trigger** ∫F·v·dt ≥ 2 N·m (physics-grounded, not proximity-triggered); Jacobian-transpose IK for ALIGN correction; wrist tilt impedance during CONTACT; 8-episode continuous-random WM generalisation test (σ = 18 ms across positions); `--collect` exports 36-column per-step CSV for IL pipelines |
| **Dexterity** | 15-DOF hand: 5 fingers × 3 joints (MCP + PIP + DIP); biomimetic rolling closure (finger stagger + joint cascade); **physics grip**: all 15 phalanx geoms active (contype 2), finger–handle contact forces measured by proximal-phalanx `gh_touch_*` sensors, knife has 1-DOF axial compliance (`knife_slide_z`), **closed-loop grip servo** adjusts MCP ctrl each step from tactile error; **bimanual stabilization**: left arm reaches maximally toward WM during cut (A2 reactive correction on WM drift); grip force bars (per-finger N) + knife-slip indicator on HUD |
| **Engineering quality** | Clean module split (`cut_trigger_robot.py`, `robot_arm_controller.py`, `episode_logger.py`); dataclass config; per-episode stats logged and printed; `--fps`/`--width`/`--height` flags |
| **Presentation** | 60 fps 1280×720 demo video; cinematic camera with 18% cut-zoom during slo-mo; 2× slow-motion SLICE phases with **force-scaled ballistic juice spray** (gravity + impact-force proportional velocity); phase-segmented HUD timeline; ✂1/✂2 cut markers; contact-force mini-chart; **blade accelerometer G-force + gyro °/s + tilt °** live on HUD; **real-time cut quality score** (0–100%, composite of tilt/gyro/force/speed) during SLICE; CUT PRECISION ★★★★★ on freeze frames; TOP VIEW overhead tactical inset; blade speed glow; cut-time comparison bar chart with σ/CV; serving plate with garnish; head gaze + bow; `✦ SERVED ✦` overlay |
| **Innovation** | **Work-integral cut trigger** (B1): cut fires only after ∫F·v·dt ≥ 2 N·m threshold — physics-grounded, not proximity-based; **progressive crack overlay** (B2): partial crack proportional to accumulated cut-work during CONTACT; **physics grip** (C1): knife body has 1-DOF axial slide joint (`knife_slide_z`), proximal phalanges collide with handle (contype 2), `gh_touch_*` sensors measure real finger–handle contact force; **closed-loop grip servo** (C2): per-step MCP ctrl adjusted from tactile error vs. target (scales with blade load); **bimanual stabilization gesture** (A2): left arm reaches to max workspace extent toward WM, shoulder reacts to WM drift; weld-reference animation (quarter slides to plate without physics instability); dual-cut quartering workflow; **force-scaled ballistic juice spray** — velocity ∝ `mj_contactForce`, Euler gravity integration per render frame; blade accelerometer for live impact-G; blade speed glow via `geom_rgba` mutation; overhead tactical inset; autonomous self-assessment (★); live contact-force history chart |

---

## How it works

```
── First cut ───────────────────────────────────────────────────────
APPROACH → ALIGN → CONTACT → SLICE → RETRACT → DONE
── Reposition half ─────────────────────────────────────────────────
REPOSITION2  (arm lifts back to HOME; half slides to cutting board)
── Second cut ──────────────────────────────────────────────────────
APPROACH2 → ALIGN2 → CONTACT2 → SLICE2 → RETRACT2 → DONE2
── Serve ───────────────────────────────────────────────────────────
KNIFE_DOWN  (arm lowers knife flat to table surface)
SWEEP       (arm sweeps quarter A toward serving plate; weld-animated slide)
LIFT        (arm rises to presentation pose; head gaze tracks plate)
FINAL       (hold; "✦ SERVED ✦" overlay)
```

| Phase | Trigger to next | Action |
|-------|----------------|--------|
| **APPROACH** (0–1.2 s) | elapsed ≥ 1.2 s | HOME → approach_end (fast smoothstep) |
| **ALIGN** | blade–WM dist < 13 cm **or** elapsed ≥ 2.0 s | approach_end → strike (slow, sensor-adaptive); left arm begins bimanual reach (extends maximally toward WM over 1.0 s) |
| **CONTACT** | `notify_cut()` on first blade–WM geom contact | fast push to STRIKE; wrist compliance; left arm held at maximum reach toward WM (bimanual stabilization) |
| **SLICE** | force < 20 N after ≥ 60% duration **or** 1.6× dur if force > 80 N | STRIKE → slice_target (quadratic Bezier + **force-adaptive duration**) |
| **RETRACT** | 1.5 s elapsed | slice_target → retract pose |
| **REPOSITION2** | 2.0 s elapsed | arm lifts to HOME; wm_half_L re-welded and animated back to cutting-board position |
| **APPROACH2** | 1.2 s elapsed | HOME → approach_end (same trajectory as first cut) |
| **ALIGN2** | blade–half dist < 13 cm **or** elapsed ≥ 2.0 s | sensor-adaptive approach to repositioned half; left arm guard |
| **CONTACT2** | `notify_cut2()` on blade–wm_left_col contact | fast push to STRIKE |
| **SLICE2** | force-adaptive (same as SLICE) | Bezier follow-through; quarters fly apart in ±Y |
| **RETRACT2** | 1.5 s elapsed | final lift-away to retract pose |
| **KNIFE_DOWN** | 0.8 s elapsed | retract → table-height knife pose; fingers open flat |
| **SWEEP** | 1.2 s elapsed | sweep_start → sweep_end (weld-animated quarter A slides to plate) |
| **LIFT** | 0.8 s elapsed | sweep_end → lift_pose (arm rises to presentation); head yaws toward plate |
| **FINAL** | — | hold; "✦ SERVED ✦" overlay |

**Sensor-adaptive transitions**: ALIGN→CONTACT and ALIGN2→CONTACT2 driven by live `blade_pos`/`wm_pos`/`left_pos` sensor distances, not fixed time.  
**Three-stage workflow**: cut whole → halves → quarters → serve. Quarter A slides to the serving plate via weld-reference animation (smooth, no physics instability).  
**Biomimetic rolling grip**: 15 finger joints close in a biological wave — fingers stagger index→middle→ring→pinky (thumb opposing), joints cascade MCP→PIP→DIP within each finger over 1.3 s.  
**Physics grip HUD**: per-finger grip force bars (N) + knife-slip indicator (mm); cut-moment white flash (5-frame impact effect).  
**Data collection mode**: `--collect` saves per-step (t, phase, arm_ctrl[0:5], finger_ctrl[15:30], blade_xyz, wm_xyz, blade_dist, blade_speed, touch_force, grip_pct, posture_rms) to `output/demo_ep<N>.csv` — full state for imitation-learning pipelines.  
**Full-body motion**: waist pitches forward (−0.22 rad) during ALIGN/CUT; head pitches + yaws toward serving plate during LIFT/FINAL; **left arm performs bimanual stabilization reach** toward WM during ALIGN/CONTACT/SLICE (max-reach configuration, 1.0 s smooth interpolation); left arm extends in presentation gesture during FINAL; slight bow (−0.07 rad) during plate presentation.  
**Episode logging** (`src/episode_logger.py`): tracks cut time, min blade–WM distance, max contact force, failure conditions.

---

## Quick start

### 1. Set up environment

```bash
conda env create -f environment.yml   # recommended
conda activate robothon
```

Or pip directly: `pip install -r requirements.txt`

Requirements: `mujoco>=3.0`, `numpy`, `imageio`, `imageio-ffmpeg`, `Pillow`.

### 2. Record demo video

```bash
python scripts/record_robot_video.py
```

Renders `output/robot_demo.mp4`:
- 2 s title card
- 8 episodes × (0.6 s intro card + 14 s simulation + 1.5 s freeze)
- 4 s summary card with all episode results

Each episode shows the **complete chef workflow**: whole WM → halves → reposition → quarters → plate serve.

Video structure per episode (≈ 14 s simulation + slow-motion cut extensions):
| Timestamp (approx) | Event |
|---|---|
| 0:02 | Episode 1 starts; arm approaches watermelon |
| 0:04 | **First cut** — sensor-triggered, white flash, **2× slow-motion follow-through**, juice spray |
| 0:05–0:08 | Retract + reposition half to cutting board; second approach |
| 0:11 | **Second cut** — quarters revealed with **2× slow-motion**, juice spray |
| 0:12 | Knife lowers to table; camera zooms in |
| 0:13 | Arm sweeps quarter to plate; weld-animation slide; **✦ PLATING ✦** overlay |
| 0:14 | Presentation pose; head gaze + bow; **✦ SERVED ✦** overlay |

HUD overlay: **phase-segmented timeline** (each of 17 control phases colour-coded + labelled), ✂1/✂2 cut markers with precise timing, **contact-force bar chart** (150×52 px live history in left panel), blade dist/speed/touch bars, **per-finger grip force bars (N) + knife-slip indicator**, posture RMS, **CUT PRECISION ★★★★★** on freeze frames, PLATING / ✦ SERVED ✦ overlays, **2× SLOW MOTION** indicator, **TOP VIEW** overhead tactical inset (lower-right, 240×135 px top-down bird's-eye perspective). Summary card shows an 8-column results table (with per-episode ★★★★★ precision rating) plus a **cut-time comparison bar chart** with average line and σ/CV consistency stats.

Optional flags:
```bash
python scripts/record_robot_video.py --fps 60 --width 1280 --height 720
python scripts/record_robot_video.py --collect    # saves per-step CSVs + run_summary.json
python scripts/record_robot_video.py --seed 7     # alternate seeded WM position set
```

### 3. Interactive teleoperation

```bash
python scripts/teleop_robot.py
```

Opens the MuJoCo interactive viewer.  Keyboard controls:

| Key | Action |
|-----|--------|
| `W` / `S` | Shoulder pitch +/− (raise / lower blade) |
| `A` / `D` | Wrist yaw +/− (swing blade left / right) |
| `Q` / `E` | Elbow +/− (extend / retract arm) |
| `Z` / `X` | Shoulder roll +/− (tilt blade in / out) |
| `SPACE` | Trigger cut NOW (in auto mode: force notify_cut; in manual: trigger sequence) |
| `TAB` | Toggle **AUTO ↔ MANUAL** mode |
| `R` | Reset episode |
| `ESC` | Quit |

In **AUTO** mode the 17-phase autonomous controller runs while you observe sensor readings  
in the viewer UI.  In **MANUAL** mode all five right-arm joints respond directly to key presses,  
letting you experiment with blade angle, approach depth, and cut timing.

Run unit tests:
```bash
pytest tests/test_cut_controller.py -v   # 27 tests covering controller, logger, scene
```

---

## Project structure

```
ff_master_cut_watermelon/
│
├── assets/
│   └── scene_robot.xml      # MJCF: FF Master robot + knife + watermelon + table
│
├── Master/                  # FF Master humanoid robot (meshes + reference MJCF)
│   ├── ff_master_fist.xml   # Original FF Master fist configuration (reference)
│   └── meshes/              # STL mesh files referenced by scene_robot.xml
│
├── src/
│   ├── cut_trigger_robot.py     # Contact detection → fire cut + launch halves
│   ├── robot_arm_controller.py  # 17-phase force-adaptive arm trajectory
│   └── episode_logger.py        # Per-episode stats + failure detection
│
├── tests/
│   └── test_cut_controller.py   # 25 pytest unit tests (ArmConfig, controller, EpisodeLogger, scene)
│
├── scripts/
│   ├── record_robot_video.py    # Render output/robot_demo.mp4 (batch, 8 episodes)
│   └── teleop_robot.py          # Interactive keyboard teleoperation (MuJoCo viewer)
│
├── output/                  # Generated videos (git-ignored)
├── requirements.txt
└── README.md
```

---

## MuJoCo features used

| Feature | Where |
|---------|-------|
| Full humanoid MJCF (34 DoF, freejoint pelvis) | `assets/scene_robot.xml` |
| **15 active finger joints** — 3 DOF/finger (MCP+PIP+DIP) × 5 fingers, position-actuated | `scene_robot.xml` |
| **Biomimetic rolling grip** — finger stagger (index→pinky) + joint cascade (MCP→PIP→DIP) | `scripts/record_robot_video.py` |
| Natural full-body posture: waist lean, head gaze tracking, left arm bent pose | `scripts/record_robot_video.py` |
| Weld equality constraint (pelvis fixed, halves parked pre-cut) | `scene_robot.xml` |
| `model.eq_data` runtime weld-reference mutation (per-episode WM offset) | `scripts/record_robot_video.py` |
| `data.eq_active` runtime constraint release | `src/cut_trigger_robot.py` |
| Contact detection (`data.contact`) | `src/cut_trigger_robot.py` |
| `mujoco.mj_contactForce` — real blade impact force (178–245 N across 8 episodes) | `scripts/record_robot_video.py` |
| Runtime model mutation (`geom_rgba`, `geom_contype`) | `src/cut_trigger_robot.py` |
| `framepos` sensor (`blade_pos`, `wm_pos`, `left_pos`, `right_pos`) — blade–WM distance triggers ALIGN→CONTACT | `scene_robot.xml` |
| `velocimeter` sensor (`blade_vel`) — live blade speed displayed on HUD | `scene_robot.xml` |
| `touch` sensor (`blade_touch`) — capacitive-style contact reading on HUD; **`gh_touch_*` × 5** — grip force on proximal phalanges (real finger–handle contact) | `scene_robot.xml` |
| `accelerometer` sensor (`blade_accel`) — peak G-force displayed on HUD during impact | `scene_robot.xml` |
| `gyro` sensor (`blade_gyro`) — blade angular velocity (°/s) on HUD; should stay near zero during precision slice | `scene_robot.xml` |
| `framequat` sensor (`blade_ori`) — blade orientation quaternion → tilt angle from vertical | `scene_robot.xml` |
| `framelinvel` sensor (`blade_linv`) — blade world-frame linear velocity vector | `scene_robot.xml` |
| Position actuators with kp/kv gains (30 total, incl. 15 finger joints) | `scene_robot.xml` |
| Named keyframe for initial state (fingers start open) | `scene_robot.xml` |
| Cut-impact flash (5-frame white overlay) + SERVED overlay | `scripts/record_robot_video.py` |
| **Force-adaptive SLICE** — SLICE exits early if blade force drops < 20 N after ≥ 60% duration (blade through WM); extends to 1.6× duration if still resisted (> 80 N); same logic applied to SLICE2 | `src/robot_arm_controller.py` |
| **Physics grip** — all 15 phalanx geoms `contype="2"`, knife handle/guard `contype="2"` → real finger–handle contact; `gh_touch_*` sensors on proximal phalanges measure grip force; knife has `knife_slide_z` (1-DOF slide joint, stiffness=30000 N/m, damping=800) for axial compliance; MCP kp doubled for ≥300 N friction capacity | `scene_robot.xml` |
| **Closed-loop grip servo** — per step: reads `gh_touch` per finger, computes error vs. adaptive target (scales with blade_touch), adjusts MCP ctrl ±6 mrad; HUD shows per-finger force bars (N) + knife slip indicator (mm) | `scripts/record_robot_video.py` |
| **Bimanual stabilization** — left arm performs max-reach gesture toward WM during ALIGN/CONTACT/SLICE (lsp=−1.05, lsr=−0.06, lsy=−1.50, lel=−1.10); smooth 1.0 s interpolation; A2 reactive correction adjusts shoulder pitch/roll proportionally to WM drift; returns to natural pose after each cut; "LEFT: STABILIZING" HUD indicator | `scripts/record_robot_video.py` |
| **Juice splash animation** — 14 spray spheres (4 on wm_half_L, 10 on quarters) fly outward in body-local frame, fade out over 50 render frames, then reset | `scene_robot.xml`, `scripts/record_robot_video.py` |
| **2× slow-motion rendering** during SLICE and SLICE2 phases (step_skip halved from 8→4) | `scripts/record_robot_video.py` |
| **Cinematic camera** — zoom-in during KNIFE_DOWN/SWEEP, zoom-out during LIFT, 18% distance shrink during cut slo-mo | `scripts/record_robot_video.py` |
| `--collect` mode: per-step demo data to CSV (phase, 5 arm ctrl, 15 finger ctrl, blade_xyz, wm_xyz, dist, speed, force, grip %, posture RMS) with named column headers | `scripts/record_robot_video.py` |
| Serving plate body (visual) + quarter weld-animated to plate during SERVE | `scene_robot.xml`, `src/cut_trigger_robot.py` |
| **Phase-segmented HUD timeline** — each control phase rendered as a distinct coloured strip with abbreviated phase label; current phase at full brightness, completed phases at 68%; ✂1/✂2 cut markers with precise timing | `scripts/record_robot_video.py` |
| **Contact-force mini-chart** — 150×52 px bar chart in HUD left panel; per-render-step force history; bars shift blue→orange at impact; peak force annotated | `scripts/record_robot_video.py` |
| **Cut precision star rating** — autonomous self-assessment on freeze frames: ★★★★★ based on cut time, contact force, posture RMS, and dual-cut completion | `scripts/record_robot_video.py` |
| **Cut-time comparison bar chart** in summary card — horizontal bars per episode with average line and σ/CV consistency stats | `scripts/record_robot_video.py` |
| **Overhead tactical inset** — 240×135 px top-down bird's-eye view composited lower-right; shows robot arm trajectory relative to WM from above | `scripts/record_robot_video.py` |
| **Blade speed glow** — `model.geom_rgba` of blade_geom lerps white → orange-red during ALIGN/CONTACT/SLICE based on live velocimeter reading; reset to original colour outside cut phases | `scripts/record_robot_video.py` |
| Title card + per-episode intro cards + end summary card | `scripts/record_robot_video.py` |
| Offscreen renderer (`mujoco.Renderer`, `MjvCamera`) | `scripts/record_robot_video.py` |

---

## Current limitations

- The cutting geometry uses a kinematic knife (position-actuated) rather than a deformable FEM mesh — the watermelon is split by constraint release, not physical tearing.

## Future improvements

- Add depth-image rendering (`mjv_updateScene` with segmentation flags) to the `--collect` pipeline for vision-based imitation learning.
- Extend to full meal-prep sequence: cucumber slicing, plating multiple portions, handoff to second arm.
- Add Leap Hand or Shadow Hand drop-in for comparison against the 15-DOF biomimetic design.

---

## Tested environment

- macOS 14 / Apple Silicon
- Python 3.11, MuJoCo 3.9.0
- conda env: `robothon`

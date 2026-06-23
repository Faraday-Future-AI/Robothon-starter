# FF Master × PrecisionCutBench

> **FF Master humanoid robot — 5-finger dexterous grip (15 DOF) — two-stage sensor-triggered watermelon cut**

The right arm executes a 10-phase cutting sequence: first it cuts the whole watermelon in half,
then repositions one half to the cutting board and cuts it into quarters. Both cuts use the
same sensor-adaptive 5-phase controller (APPROACH → ALIGN → CONTACT → SLICE → RETRACT).
The five-finger hand features **3 hinge joints per finger** (MCP + PIP + DIP), position-actuated
with independent PD gains. The grip forms progressively during the approach phase over 1.3 s.

- **Competition**: Robothon 2026
- **AI tool**: Claude Code
- **Engine**: MuJoCo 3.x, no GPU, no ROS, no Gymnasium

---

## How it works

```
── First cut ───────────────────────────────────────────────────────
APPROACH → ALIGN → CONTACT → SLICE → RETRACT → DONE
── Reposition half ─────────────────────────────────────────────────
REPOSITION2  (arm lifts back to HOME; half slides to cutting board)
── Second cut ──────────────────────────────────────────────────────
APPROACH2 → ALIGN2 → CONTACT2 → SLICE2 → RETRACT2 → DONE2
```

| Phase | Trigger to next | Action |
|-------|----------------|--------|
| **APPROACH** (0–1.5 s) | elapsed ≥ 1.5 s | HOME → approach_end (fast smoothstep) |
| **ALIGN** | blade–WM dist < 13 cm **or** elapsed ≥ 2.0 s | approach_end → strike (slow, sensor-adaptive) |
| **CONTACT** | `notify_cut()` on first blade–WM geom contact | fast push to STRIKE; wrist compliance |
| **SLICE** | 0.35 s elapsed | STRIKE → slice_target (quadratic Bezier follow-through) |
| **RETRACT** | 1.5 s elapsed | slice_target → retract pose |
| **REPOSITION2** | 2.0 s elapsed | arm lifts to HOME; wm_half_L re-welded and animated back to cutting-board position |
| **APPROACH2** | 1.5 s elapsed | HOME → approach_end (same trajectory as first cut) |
| **ALIGN2** | blade–half dist < 13 cm **or** elapsed ≥ 2.0 s | sensor-adaptive approach to repositioned half |
| **CONTACT2** | `notify_cut2()` on blade–wm_left_col contact | fast push to STRIKE |
| **SLICE2** | 0.35 s elapsed | Bezier follow-through; quarters fly apart in ±Y |
| **RETRACT2** | 1.5 s elapsed | final lift-away to retract pose |

**Sensor-adaptive transitions**: ALIGN→CONTACT and ALIGN2→CONTACT2 are both driven by live `blade_pos`/`wm_pos`/`left_pos` sensor distances, not fixed time.  
**Two-stage cut**: first cut splits the whole WM into halves; both halves remain on the table (±0.10 m/s slide, no upward launch). Second cut splits the left half into quarters, which also stay on the table surface.  
**Repositioning**: after RETRACT, `wm_L_weld` equality constraint is re-enabled and its reference position is animated over 1 s from the half's landing position back to the original cutting-board position. The arm simultaneously lifts back to HOME in REPOSITION2.  
**Full-body motion**: waist pitches forward (−0.22 rad) during ALIGN/CUT/ALIGN2/CUT2 for natural lean; head pitches down (−0.28 rad) to gaze at the target; left arm holds a relaxed bent pose throughout.  
**Dexterous grip**: 15 finger joints (MCP+PIP+DIP × 5 fingers) close progressively over 1.3 s; grip % shown live on HUD.  
**Episode logging** (`src/episode_logger.py`): tracks first-cut time, min blade–WM distance, max contact force, and failure conditions.

---

## Quick start

### 1. Install

```bash
pip install -r requirements.txt
```

Requirements: `mujoco>=3.0`, `numpy`, `imageio`, `imageio-ffmpeg`, `Pillow`.

### 2. Record demo video

```bash
python scripts/record_robot_video.py
```

Renders `output/robot_demo.mp4`:
- 2 s title card
- 4 episodes × (0.6 s intro card + 12.5 s simulation + 1.5 s freeze)
- 4 s summary card with all episode results

Each episode shows the full two-cut sequence: whole WM → halves → reposition → quarters.

HUD overlay per frame: phase timeline bar, blade distance, blade speed, touch sensor,
grip % bar, posture RMS, phase label, 15-DOF badge, cut/fail overlay.

Optional flags:
```bash
python scripts/record_robot_video.py --fps 60 --width 1280 --height 720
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
│   ├── robot_arm_controller.py  # 5-phase sensor-adaptive arm trajectory
│   └── episode_logger.py        # Per-episode stats + failure detection
│
├── scripts/
│   └── record_robot_video.py    # Render output/robot_demo.mp4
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
| Progressive grip animation (fingers curl closed over 1.3 s, smoothstep) | `scripts/record_robot_video.py` |
| Natural full-body posture: waist lean, head gaze tracking, left arm bent pose | `scripts/record_robot_video.py` |
| Weld equality constraint (pelvis fixed, halves parked pre-cut) | `scene_robot.xml` |
| `model.eq_data` runtime weld-reference mutation (per-episode WM offset) | `scripts/record_robot_video.py` |
| `data.eq_active` runtime constraint release | `src/cut_trigger_robot.py` |
| Contact detection (`data.contact`) | `src/cut_trigger_robot.py` |
| `mujoco.mj_contactForce` — real blade impact force (246–280 N) | `scripts/record_robot_video.py` |
| Runtime model mutation (`geom_rgba`, `geom_contype`) | `src/cut_trigger_robot.py` |
| `framepos` sensor (`blade_pos`, `wm_pos`) — blade–WM distance triggers ALIGN→CONTACT | `scene_robot.xml` |
| `velocimeter` sensor (`blade_vel`) — live blade speed displayed on HUD | `scene_robot.xml` |
| `touch` sensor (`blade_touch`) — capacitive-style contact reading on HUD | `scene_robot.xml` |
| Position actuators with kp/kv gains (30 total, incl. 15 finger joints) | `scene_robot.xml` |
| Named keyframe for initial state (fingers start open) | `scene_robot.xml` |
| HUD: phase timeline bar, blade dist/speed/touch bars, grip %, posture RMS, 15-DOF badge | `scripts/record_robot_video.py` |
| Title card + per-episode intro cards + end summary card | `scripts/record_robot_video.py` |
| Offscreen renderer (`mujoco.Renderer`, `MjvCamera`) | `scripts/record_robot_video.py` |

---

## Tested environment

- macOS 14 / Apple Silicon
- Python 3.11, MuJoCo 3.9.0
- conda env: `robothon`

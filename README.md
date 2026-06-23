# FF Master × PrecisionCutBench

> **FF Master humanoid robot — 5-finger grip — sensor-triggered watermelon cut**

The right arm executes a smoothstep swing trajectory; on first blade contact the cut fires
instantly: the whole watermelon disappears, two halves fly apart with upward launch velocity.

- **Competition**: Robothon 2026
- **AI tool**: Claude Code
- **Engine**: MuJoCo 3.x, no GPU, no ROS, no Gymnasium

---

## How it works

```
APPROACH → ALIGN → CONTACT → SLICE → RETRACT
```

| Phase | Trigger to next | Action |
|-------|----------------|--------|
| **APPROACH** (0–1.5 s) | elapsed ≥ 1.5 s | HOME → approach_end (fast smoothstep) |
| **ALIGN** | blade–WM dist < 13 cm **or** elapsed ≥ 2.0 s | approach_end → strike (slow, sensor-adaptive) |
| **CONTACT** | `notify_cut()` called on first geom contact | fast push to STRIKE pose; arm locks orientation |
| **SLICE** | 0.35 s elapsed | STRIKE → slice_target (follow-through cut motion) |
| **RETRACT** | 1.5 s elapsed | slice_target → safe retract pose |

**Adaptive transition**: ALIGN → CONTACT is driven by live `blade_pos` and `wm_pos` sensor distance, not fixed time.  
**Blade orientation**: knife body is rotated 180° around the wrist z-axis (`euler="0 0 180"`) so the cutting edge (刀刃) leads into the watermelon, not the spine (刀背). Visual asymmetry added via `blade_spine` and `blade_edge_vis` geoms.  
**Cut detection** (`src/cut_trigger_robot.py`): first `blade_geom ↔ wm_whole` contact fires the cut; halves launch with `vz = 1.2 m/s`.  
**Episode logging** (`src/episode_logger.py`): tracks cut time, min blade–WM distance, max contact force, and failure conditions (timeout, excess force).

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

Renders `output/robot_demo.mp4` — 4 episodes × 4.5 s, title card + HUD overlay.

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
| Weld equality constraint (pelvis fixed, halves parked pre-cut) | `scene_robot.xml` |
| `data.eq_active` runtime constraint release | `src/cut_trigger_robot.py` |
| Contact detection (`data.contact`) | `src/cut_trigger_robot.py` |
| Runtime model mutation (`geom_rgba`, `geom_contype`) | `src/cut_trigger_robot.py` |
| `framepos` sensor (watermelon position) | `scene_robot.xml` |
| Position actuators with kp gains | `scene_robot.xml` |
| Named keyframe for initial state | `scene_robot.xml` |
| Offscreen renderer (`mujoco.Renderer`, `MjvCamera`) | `scripts/record_robot_video.py` |

---

## Tested environment

- macOS 14 / Apple Silicon
- Python 3.11, MuJoCo 3.9.0
- conda env: `robothon`

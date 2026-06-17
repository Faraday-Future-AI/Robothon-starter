# LEAP Hand 3-Ball Sort

**FFAI Robothon Summer 2026**
UUID: 25f95080-faa3-44cb-8b83-75a9e6de8906

## Overview

A MuJoCo-based dexterous manipulation simulation featuring the LEAP Hand (16-DOF) mounted on a 3-axis gantry. The demo performs **autonomous pick-and-sort** of three colored spheres into matching bins using a **scoop grasp** technique.

### How it works

The LEAP Hand with identity quat has fingers that extend **horizontally** from the palm — impractical for pinch grasping a ball on a table. Instead, the demo uses a **side-approach scoop**:

1. **Approach** — Gantry positions palm behind the ball (x offset -4cm), fingers extended past it
2. **Descend** — Lower to scoop height (z=0.30)
3. **Curl** — PIP/DIP joints curl (1.5 rad), moving finger tips **down 3.5cm and backward 3.4cm**; thumb converges toward center (th_cmc=1.5, th_mcp=1.5)
4. **Scoop** — Gantry rises from z=0.30→0.40 with curled fingers; ball is cradled and lifted
5. **Carry** — Transport to color-matched bin at z=0.40
6. **Release** — Descend to z=0.31, slowly open fingers; ball drops ~2cm into bin
7. **Return** — Lift to z=0.45, move to next ball

### Camera

The demo features **multi-angle camera switching** with 4 presets:

| Preset | Angle | Used during |
|--------|-------|-------------|
| 👁️ **god** | Straight down (elevation=-90°) | Opening, carry, release settle |
| 🎯 **track** | Right side (azimuth=90°) | Descend, scoop, bin descend |
| 🔍 **closeup** | Tight side view | Finger curl, ball release |
| 📐 **wide** | Wide angled | Hand approach, return |

The camera **auto-tracks** the hand position using `cam.lookat`, keeping the action centered.

### Release

- Palm offset `BIN_OFFSET = -0.02` places ball at bin center when fingers open
- Slow 30-frame finger opening drops ball only 3cm into bin
- Return lifts to z=0.48 (20cm above bin) before moving away

## Requirements

- Python 3.10+
- `mujoco>=3.0`
- `imageio` + `imageio-ffmpeg` (for video)
- `numpy`

## How to Run

```bash
# Install
pip install mujoco imageio imageio-ffmpeg numpy

# Run with video
python run_demo.py

# Run without video (fast)
python run_demo.py --no-video

# Quality options
python run_demo.py --quality low      # 80x60 @ 6fps (fastest)
python run_demo.py --quality medium   # 160x120 @ 10fps
python run_demo.py --quality high     # 320x240 @ 15fps
```

## Files

| File | Description |
|------|-------------|
| `scene_leap_task.xml` | MuJoCo scene: LEAP Hand, gantry, 3 balls, 3 bins, touch sensor |
| `run_demo.py` | Control script with scoop grasp + video rendering |
| `registration.json` | Participant UUID |
| `vendor/leap_hand/` | LEAP Hand 3D mesh assets (from official repo) |
| `demo.mp4` | Generated demo video |

## Scene Layout

- **Table**: z=0.245 (surface)
- **Balls**: 1.8cm radius, placed at z=0.27 (on table surface)
  - Red: (0.00, 0.00) → Red bin: (0.26, 0.26)
  - Green: (-0.10, 0.10) → Green bin: (-0.26, 0.26)
  - Blue: (0.10, -0.10) → Blue bin: (0.26, -0.26)
- **Gantry**: 3-axis slide joints, kp=3000, kv=50
- **Touch sensor**: palm_touch_site for contact detection

## Technical Notes

- Uses EGL for headless rendering (set `MUJOCO_GL=egl`)
- Gantry must be at stable z before finger curl to avoid oscillation
- Bin geoms have full collision (`contype`/`conaffinity` removed from defaults)
- Processing order: Green → Red → Blue (avoids thumb-ball collision during carry)

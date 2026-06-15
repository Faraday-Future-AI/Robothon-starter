# Robothon: Watermelon Cutter

A MuJoCo MVP simulation of a pendulum-blade robot arm that cuts a watermelon.

- **Competition**: Robothon
- **AI tool used**: Claude Code
- **Engine**: MuJoCo 3.x (no GPU required)

---

## What it does

A support frame above a table holds a single-joint pendulum arm.
The arm starts at +80° from vertical, holds briefly, then swings down under a position actuator.
When the blade contacts the watermelon, a **one-shot cut trigger** fires:

- The whole watermelon geom is hidden and removed from collision.
- Two pre-placed half-ellipsoids are teleported to the cut position and given opposing velocities.
- The blade's collision is disabled so it passes through cleanly.
- Both halves fall and slide under MuJoCo gravity.

---

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

Requirements: `mujoco>=3.0`, `numpy`, `imageio`, `imageio-ffmpeg`.  
No GPU, no ROS, no Gymnasium.

### 2. Verify the scene loads

```bash
python scripts/verify_scene.py
```

Expected output: `ALL CHECKS PASSED ✓`  
Confirms the MJCF scene loads, the home keyframe is set, and the watermelon is stable with no initial blade overlap.

### 3. Run the interactive viewer

```bash
python scripts/run_demo.py
```

Opens the MuJoCo passive viewer in real time. Close the window to exit.  
The terminal prints `*** CUT at t=…s ***` when the blade triggers.

Optional headless check (no display needed):

```bash
python scripts/run_demo.py --headless
```

Prints a per-step trajectory table and reports cut time and half-separation distance.

### 4. Record the demo video

```bash
python scripts/record_video.py
```

Renders offline and writes `output/demo.mp4` (≈4 s, 60 fps, 640×480).  
No display required. Optional flags:

```bash
python scripts/record_video.py --duration 5 --fps 60 --width 1280 --height 720
```

---

## Project structure

```
robothon-watermelon/
│
├── assets/
│   └── scene.xml           # MJCF scene: table, watermelon, pendulum arm, blade,
│                           #   pre-placed halves, support frame, home keyframe
│
├── src/
│   ├── controller.py       # SwingController — 3-phase trajectory (hold/swing/done)
│   └── cut_trigger.py      # CutTrigger — blade contact detection + one-shot cut
│
├── scripts/
│   ├── verify_scene.py     # Phase-1 sanity check: loads scene, checks no overlap
│   ├── run_demo.py         # Interactive viewer demo (+ --headless mode)
│   └── record_video.py     # Offscreen render → output/demo.mp4
│
├── output/                 # Generated videos (git-ignored)
├── requirements.txt
└── README.md
```

---

## Key MuJoCo features used

| Feature | Where |
|---|---|
| MJCF model (bodies, geoms, joints, actuators) | `assets/scene.xml` |
| Freejoint (watermelon, halves) | `scene.xml` |
| Hinge joint + position actuator | `scene.xml` |
| Named keyframe for initial state | `scene.xml` |
| Contact detection (`data.contact`) | `src/cut_trigger.py` |
| Runtime model mutation (`geom_rgba`, `geom_contype`) | `src/cut_trigger.py` |
| Offscreen renderer (`mujoco.Renderer`) | `scripts/record_video.py` |
| Passive viewer (`mujoco.viewer.launch_passive`) | `scripts/run_demo.py` |

---

## Tested environment

- macOS 14 / Apple Silicon
- Python 3.11
- MuJoCo 3.9.0
- conda environment: `robothon`

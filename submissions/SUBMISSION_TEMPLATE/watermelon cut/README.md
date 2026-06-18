# PrecisionCutBench

> **AI-controlled contact manipulation — sensor-driven, gate-checked, not scripted.**

The agent reads live sensor data every step, evaluates two explicit gate conditions, and decides whether to cut. Watermelon position is randomised each episode; the agent must detect the offset, correct for it, and confirm alignment before committing to the swing.

```
Decision chain (runs every step):
  wm_pos sensor  →  lateral error  →  ALIGN  →  gate check  →  CUT or BLOCKED
```

- **Competition**: Robothon 2025
- **AI tool**: Claude Code
- **Engine**: MuJoCo 3.x, no GPU, no ROS, no Gymnasium

---

## What the AI agent actually does

This is not a scripted demo. The agent uses a **sensor-driven state machine** with explicit decision points:

```
ALIGN → HOLD → SWING → DONE
```

| Phase | Sensor input | AI action |
|-------|-------------|-----------|
| **ALIGN** | `wm_pos` (framepos) → lateral error | Drive `act_lateral` to minimise `|j_lateral − wm_x|` |
| **HOLD** | error < 8 mm for 120 ms | Lock carriage, wait for vibration to settle |
| **SWING** | — | Execute smoothstep swing trajectory |
| **CUT gate** | `blade_vel` (speed), `j_lateral − wm_x` (alignment) | Fire cut **only if** both gate conditions pass |

The watermelon position is **randomised** each episode (`wm_x ∈ [−0.05, +0.05] m`).
The agent must actively correct for lateral offset before committing to the swing.

### Cut gate (two hard conditions)

```
lat_ok   = |j_lateral − wm_x| < 12 mm     ← alignment quality
speed_ok = 0.40 m/s ≤ blade_speed ≤ 3.50 m/s  ← swing speed window
```

Both must pass. The video overlay shows each condition in real time.

---

## Baseline comparison

| Controller | Alignment | Gate | Typical lat_err @ cut |
|-----------|-----------|------|----------------------|
| Open-loop swing | ✗ none | ✗ none | ~110 mm (arm geometry) |
| **PhaseController (this work)** | ✓ sensor-driven | ✓ two-condition | **1–2 mm** |

The 50× reduction in lateral error at cut time is the direct result of the sensor-driven alignment loop.

---

## Quick start

### 1. Install

```bash
pip install -r requirements.txt
```

Requirements: `mujoco>=3.0`, `numpy`, `imageio`, `imageio-ffmpeg`, `Pillow`.

### 2. Verify scene

```bash
python scripts/verify_scene.py
```

Expected: `ALL CHECKS PASSED ✓`  
Confirms scene loads, home keyframe is valid, blade has no initial contact.

### 3. Run demo (original open-loop)

```bash
python scripts/run_demo.py --headless
```

Prints the phase trajectory and final half-separation distance.

### 3b. Teleop mode (interactive control)

```bash
python scripts/run_demo.py --mode teleop
```

Arrow keys (focus the **terminal** window):
- `← →` — move carriage ±5 mm
- `↑` — trigger swing once aligned
- `↓` — reset to home
- `q` — quit

Terminal prints live sensor readings: `j_lateral`, `lat_err`, `blade_speed`, `touch_force`, `swing_frc` (actuatorfrc), `lat_frc`.

### 4. Record benchmark video (sensor-driven AI)

```bash
python scripts/record_benchmark_video.py
```

Renders `output/benchmark.mp4` — 4 randomised episodes with HUD overlay showing:
- `carriage_err` (mm) and gate OK/FAIL in real time
- `blade_speed` (m/s) gate status
- Phase label (ALIGN / HOLD / SWING / DONE)
- **GATE PASS → CUT EXECUTED** banner on cut step

Optional flags:
```bash
python scripts/record_benchmark_video.py --episodes 6 --fps 60 --width 1280 --height 720
```

### 5. Record original demo video

```bash
python scripts/record_video.py
```

Renders `output/demo.mp4` — 12 cycles, static camera, no overlay.

---

## Project structure

```
robothon-mujoco/
│
├── assets/
│   └── scene.xml           # MJCF: 2-DoF arm (j_swing + j_lateral),
│                           #   sensors, watermelon, halves, keyframe
│
├── src/
│   ├── phase_controller.py # PhaseController — ALIGN→HOLD→SWING→DONE
│   │                       #   reads wm_pos, blade_vel sensors
│   ├── controller.py       # SwingController — open-loop baseline
│   └── cut_trigger.py      # CutTrigger — contact detection + sensor gate
│
├── scripts/
│   ├── verify_scene.py          # Scene integrity check
│   ├── run_demo.py              # Headless / viewer demo
│   ├── record_video.py          # Open-loop demo video
│   └── record_benchmark_video.py # AI benchmark video with HUD overlay
│
├── output/                 # Generated videos (git-ignored)
├── requirements.txt
└── README.md
```

---

## MuJoCo features used

| Feature | Where |
|---------|-------|
| MJCF bodies, geoms, joints, actuators | `assets/scene.xml` |
| Freejoint (watermelon, halves) | `scene.xml` |
| Hinge joint + slide joint (2-DoF arm) | `scene.xml` |
| Position actuators with PD gains | `scene.xml` |
| Named keyframe for initial state | `scene.xml` |
| `framepos` sensors (blade tip, watermelon, halves) | `scene.xml` |
| `velocimeter` sensor (blade speed) | `scene.xml` |
| `touch` sensor (blade contact force) | `scene.xml` |
| **`actuatorfrc` sensors** (swing torque, lateral force) | `scene.xml` |
| **`equality` weld constraint** (watermelon locked pre-cut, released on contact) | `scene.xml` + `cut_trigger.py` |
| **`data.eq_active`** runtime constraint toggle | `src/cut_trigger.py` |
| Contact detection (`data.contact`) | `src/cut_trigger.py` |
| Runtime model mutation (`geom_rgba`, `geom_contype`) | `src/cut_trigger.py` |
| Sensor-driven control loop (`data.sensordata`) | `src/phase_controller.py` |
| Offscreen renderer (`mujoco.Renderer`) | `scripts/record_*.py` |
| Passive viewer | `scripts/run_demo.py` |
| **Teleop mode** (arrow-key live control + sensor readout) | `scripts/run_demo.py --mode teleop` |

---

## Tested environment

- macOS 14 / Apple Silicon
- Python 3.11, MuJoCo 3.9.0
- conda env: `robothon`

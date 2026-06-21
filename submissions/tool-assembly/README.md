# 🔨🪚 Two-Hand Hammering — LEAP Hand Dual-Arm Nail & Hammer

> FFAI Robothon Summer 2026 · Embodied-AI Hackathon

## Overview

A **dual-LEAP Hand** robotic system that performs tool-assisted hammering:
- **Left Hand**: Picks up a nail from the table, transports it to the wood block target
- **Right Hand**: Picks up a hammer, raises it, and strikes the nail head 4 times
- **Kinematic Parenting**: Both tools are kinematically parented to their respective palms for stable hold

## How to Run

```bash
pip install mujoco imageio[ffmpeg]
python3 run.py --no-video    # run without recording
python3 run.py --record demo.mp4  # record video
```

## Project Structure
```
tool-assembly/
├── scene.xml          # MuJoCo scene: 2 gantries + 2 LEAP Hands + nail + hammer + wood block
├── run.py             # Dual-arm control: ready → grasp → transport → hammer → release
├── registration.json  # Participant registration UUID
├── README.md          # This file
└── vendor/leap_hand/  # LEAP Hand assets
```

## Technical Details

| Element | Position (x, y, z) | Notes |
|---------|-------------------|-------|
| Nail on table | (0.05, 0.10, 0.255) | Picked up by LH |
| Hammer on table | (0.05, -0.10, 0.255) | Picked up by RH |
| Wood block | (0.35, 0.0, 0.24) | Nail target (top at z=0.27) |
| Nail head target | x = 0.35, z = 0.27 | Hammer face strikes here |

**Control**: Ctrl-based gantry positioning (kp=5000) + kinematic tool parenting (qpos override after physics step).

**Hammering**: 4 strikes + 1 final hard strike. Each cycle: raise Z+0.10m → rapid descend to nail head.

# LEAP Hand Dexterous Manipulation

**FFAI Robothon Summer 2026**  
UUID: 25f95080-faa3-44cb-8b83-75a9e6de8906

## Overview

A MuJoCo-based dexterous manipulation simulation featuring the LEAP Hand (16-DOF dexterous hand). The demo demonstrates multi-finger coordination through 8 phases of articulated finger motion, showcasing the hand's independent joint control capabilities.

## How to Run

```bash
# Install
pip install mujoco imageio imageio-ffmpeg

# Run with video
python run_demo.py

# Run without video (headless)
python run_demo.py --no-video
```

## Files

| File | Description |
|------|-------------|
| `scene_leap_task.xml` | MuJoCo scene (LEAP Hand + table + sorting bins) |
| `run_demo.py` | Control script + video renderer |
| `registration.json` | Participant UUID |
| `vendor/` | LEAP Hand 3D mesh assets |
| `output/demo.mp4` | Demo video (generated) |
| `output/trajectory.json` | Motion data (generated) |

## Demo Phases

1. **Open hand** — initial state
2. **Individual finger curl** — each finger independently articulates
3. **Finger wave** — coordinated sequential motion
4. **Half articulation** — moderate grasp pose
5. **Power grasp** — full finger curl
6. **In-hand sequence** — alternating finger loosening while maintaining grasp
7. **Thumb opposition** — independent thumb motion
8. **Gradual release** — controlled opening

---

# LEAP Hand 灵巧手操作演示

## 概览

基于 MuJoCo 的灵巧手精细操作仿真，展示 LEAP Hand 16 自由度多指协调控制能力。

## 运行

```bash
pip install mujoco imageio imageio-ffmpeg
python run_demo.py
```

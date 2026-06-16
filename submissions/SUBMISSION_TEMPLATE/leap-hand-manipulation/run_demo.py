#!/usr/bin/env python3
"""LEAP Hand + Gantry — Grasp Demo (终极简化版)"""

import json, os, time
from pathlib import Path
import numpy as np
import mujoco
try: import imageio
except: imageio = None
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--no-video', action='store_true')
args = parser.parse_args()

ROOT = Path(__file__).resolve().parent
SCENE = ROOT / "scene_leap_task.xml"
OUT = ROOT / "."
OUT.mkdir(exist_ok=True)

print("="*50); print("LEAP Hand Grasp Demo"); print("="*50)

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)
print(f"  {m.nbody}b {m.njnt}j {m.nu}a")
B = {m.body(i).name: i for i in range(m.nbody)}

def st(n=5):
    for _ in range(n): mujoco.mj_step(m, d)

# Poses: all poses are [16 finger ctrl values]
# Ring finger at y=-0.068 - the ball is placed there
# Pinch: Index + Middle + Thumb squeeze toward center
OPEN  = np.zeros(16)
READY = np.array([0.2,0,0.2,0.1]*3 + [0.5,0.2,0.5,0.3])  # slightly open
PINCH = np.array([1.5,0.2,1.2,1.0]*3 + [1.8,0.4,1.5,1.2])  # 更强抓取

def sg(x, y, z):
    d.ctrl[16], d.ctrl[17], d.ctrl[18] = x, y, z

def lerp_ctrl(start, end, steps, fn=None):
    for i in range(steps):
        t=(i+1)/steps
        d.ctrl[:] = np.array(start)*(1-t) + np.array(end)*t
        st(3)
        if fn: fn()

# ── Video ──
wr = None
if not args.no_video:
    for gl in ['glfw','egl']:
        try:
            os.environ['MUJOCO_GL'] = gl; W, H = 1280, 720
            ctx = mujoco.GLContext(W, H); ctx.make_current()
            cam = mujoco.MjvCamera(); cam.type = 0
            cam.lookat = np.array([0.0, 0.0, 0.25])
            cam.distance = 0.50; cam.azimuth = 45; cam.elevation = -30
            ren = mujoco.Renderer(m, H, W)
            wr = imageio.get_writer(str(OUT/"demo.mp4"), fps=30, codec='h264', quality=8)
            print("Video ready"); break
        except: continue

if wr:
    def rc(): ren.update_scene(d, cam); wr.append_data(ren.render().copy())
    def rn(n):
        for _ in range(n): st(2); rc()
    def cap(n):
        for i in range(n):
            mujoco.mj_step(m, d)
            if i%5==0: ren.update_scene(d, cam); wr.append_data(ren.render().copy())
else:
    def rc(): st(5)
    def rn(n): st(n*5)
    def cap(n): st(n)

# SETUP
mujoco.mj_resetData(m, d)
d.qpos[0:3] = [0.0, 0.0, 0.40]
# ONE ball right at fingertip center (y=0, x=0.06)
d.qpos[19:26] = [0.01, -0.05, 0.27, 1, 0, 0, 0]  # 球在手指实际交汇点
d.ctrl[:] = np.zeros(19)
sg(0.0, 0.0, 0.35)
mujoco.mj_forward(m, d)

print("Settling...")
for _ in range(2000): mujoco.mj_step(m, d)

# DEMO: Approach → Descend → Slow Pinch → Lift → Release
print("\n→ Grasping red sphere")

# Approach
print("[APPROACH]")
lerp_ctrl(np.zeros(19), [*OPEN, 0.01, -0.05, 0.40], 30, rc)  # palm over ball
rn(10)

# Form ready pose
print("[READY]")
lerp_ctrl(d.ctrl.copy(), [*READY, 0.01, -0.05, 0.35], 20, rc)
rn(10)

# Descend
print("[DESCEND]")
lerp_ctrl(d.ctrl.copy(), [*READY, 0.01, -0.05, 0.26], 20, rc)  # 降到球赤道
rn(8)

# Grasp - ULTRA SLOW
print("[GRASP]")
lerp_ctrl(d.ctrl.copy(), [*PINCH, 0.01, -0.05, 0.26], 200, rc)  # 3秒！
rn(80)

# Lift
print("[LIFT]")
lerp_ctrl(d.ctrl.copy(), [*PINCH, 0.01, -0.05, 0.40], 20, rc)
rn(15)

# Release
print("[RELEASE]")
lerp_ctrl(d.ctrl.copy(), [*OPEN, 0.06, 0.0, 0.40], 20, rc)
rn(20)

# Return
print("[RETURN]")
lerp_ctrl(d.ctrl.copy(), np.zeros(19), 20, rc)
rn(15)

print("\nDone!")

if wr:
    wr.close()
    sz = (Path(str(OUT/"demo.mp4")).stat().st_size)/1024
    print(f"Video: {OUT/'demo.mp4'} ({sz:.0f} KB)")

#!/usr/bin/env python3
"""LEAP Hand 3-Ball Sort — FFAI Robothon 2026"""
import os
import sys
# Auto-select GL backend: Windows → glfw, Linux headless → egl
if sys.platform == 'win32':
    os.environ['MUJOCO_GL'] = 'glfw'
else:
    os.environ['MUJOCO_GL'] = 'egl'
import numpy as np, mujoco
from pathlib import Path
try: import imageio
except: imageio = None
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--no-video', action='store_true')
parser.add_argument('--quality', type=str, default='high', choices=['low','medium','high','ultra'])
args = parser.parse_args()

ROOT = Path(__file__).resolve().parent
SCENE = ROOT / "scene_leap_task.xml"
OUT = ROOT / "."

m = mujoco.MjModel.from_xml_path(str(SCENE))
d = mujoco.MjData(m)
B = {m.body(i).name: i for i in range(m.nbody)}
print(f"LEAP Hand 3-Ball Sort ({m.nbody}b, {m.njnt}j, {m.nu}a)")

GRIP = np.array([0.3,0.0,1.5,1.5, 0.3,0.0,1.5,1.5, 0.0,0.0,0.0,0.0, 1.5,0.3,1.5,1.2])
G_OFFSET = -0.04   # palm behind ball for scoop approach
BIN_OFFSET = -0.02  # palm slightly left of bin center (fingers push ball to center)

BALLS = [
    ('green_sphere', 26, [-0.10,0.10,0.27], [-0.26, 0.26]),
    ('red_sphere',   19, [0.00,0.00,0.27],  [ 0.26, 0.26]),
    ('blue_sphere',  33, [ 0.10,-0.10,0.27], [ 0.26,-0.26]),
]

QUAL = {'low':(80,60,6,3), 'medium':(160,120,10,3), 'high':(480,360,15,2), 'ultra':(640,480,20,2)}
VID_W, VID_H, VID_FPS, VID_EVERY = QUAL[args.quality]

# ── Camera presets (方案1: 俯视) ──
# All cameras look straight or steeply down from above
# Camera tracks the ball — ball is always centered, hand visible around it
CAM_PRESETS = {
    'god':     (  0, -90, 0.80, 0.30),  # 正上方俯拍, 看全局
    'track':   (  0, -80, 0.70, 0.25),  # 略斜, 看手抓球深度
    'closeup': (  0, -85, 0.50, 0.25),  # 近俯拍, 手指curl细节
    'wide':    (  0, -88, 1.00, 0.30),  # 远俯拍, 全场
}
_cam_name = 'god'

def set_cam(name):
    """Switch camera preset."""
    global _cam_name
    _cam_name = name
    if name in CAM_PRESETS and wr:
        az, el, dist, lz = CAM_PRESETS[name]
        cam.azimuth = az; cam.elevation = el
        cam.distance = dist

# ── Video ──
wr = None
if not args.no_video:
    try:
        ctx = mujoco.GLContext(VID_W, VID_H)
        ctx.make_current()
        cam = mujoco.MjvCamera(); cam.type = 0
        cam.lookat = np.array([0.0,0.0,0.25])
        # Apply default preset
        az, el, dist, lz = CAM_PRESETS['track']
        cam.azimuth = az; cam.elevation = el; cam.distance = dist
        ren = mujoco.Renderer(m, VID_H, VID_W)
        # Higher quality presets for ultra/high
        if args.quality in ('ultra', 'high'):
            enc_params = ['-preset','medium','-crf','23']
        else:
            enc_params = ['-preset','ultrafast','-crf','30']
        wr = imageio.get_writer(str(OUT/"demo.mp4"), fps=VID_FPS, codec='h264',
                                output_params=enc_params)
        print(f"Video ON ({VID_W}x{VID_H} @ {VID_FPS}fps)")
    except Exception as e:
        print(f"Video init failed: {e}")

_fc = 0
_track_body = 'palm'  # body name to track (changes to ball during demo)

def rec():
    """Record frame. Camera tracks current ball during demo, palm otherwise."""
    global _fc
    _fc += 1
    if wr and _fc % VID_EVERY == 0:
        target = d.xpos[B[_track_body]]
        cam.lookat = np.array([target[0], target[1], 0.25])
        ren.update_scene(d, cam)
        wr.append_data(ren.render().copy())

def st(n):
    for _ in range(n): mujoco.mj_step(m, d)

def step(n=3):
    """Step n times, record once."""
    for _ in range(n-1): mujoco.mj_step(m, d)
    mujoco.mj_step(m, d); rec()

# ── Hand transparency (view ball inside curled fingers) ──
# Find all geom IDs belonging to the hand body tree
_HAND_BODIES = {'palm','if_bs','if_px','if_md','if_ds',
                'mf_bs','mf_px','mf_md','mf_ds',
                'rf_bs','rf_px','rf_md','rf_ds',
                'th_mp','th_bs','th_px','th_ds'}
_HAND_GEOMS = [i for i in range(m.ngeom) 
               if m.body(int(m.geom(i).bodyid[0])).name in _HAND_BODIES]

def set_hand_alpha(a):
    """Set hand transparency. 0=invisible, 1=opaque."""
    for i in _HAND_GEOMS:
        m.geom_rgba[i][3] = a

# ── SETUP ──
mujoco.mj_resetData(m, d)
d.qpos[0:3] = [G_OFFSET, 0.0, 0.45]
for name, idx, pos, _ in BALLS:
    d.qpos[idx:idx+7] = [*pos, 1, 0, 0, 0]
d.ctrl[:] = np.zeros(19)
d.ctrl[16:19] = [G_OFFSET, 0.0, 0.35]
mujoco.mj_forward(m, d)
for _ in range(2000): mujoco.mj_step(m, d)

for name, _, _, _ in BALLS:
    p = d.xpos[B[name]]
    print(f"  {name}: ({p[0]:.2f},{p[1]:.2f},{p[2]:.3f})")

# ── DEMO ──
print("\n=== 3-Ball Sort Demo ===")
set_cam('god'); rec(); rec()

for bi, (name, _, start, bin_xy) in enumerate(BALLS):
    _track_body = name  # camera tracks this ball
    set_cam('god'); rec()  # first frame shows ball position
    bp = d.xpos[B[name]]
    gx = bp[0] + G_OFFSET; gy = bp[1]
    print(f"\n{name[0].upper()} ({bp[0]:.2f},{bp[1]:.2f})", end=" ")
    
    # Approach — for first ball, quick horizontal only (already at right height)
    cx, cy = d.ctrl[16], d.ctrl[17]
    if abs(cx - gx) < 0.01 and abs(cy - gy) < 0.01 and d.ctrl[18] < 0.37:
        pass
    else:
        set_cam('wide')
        for i in range(25):
            t = (i+1)/25
            d.ctrl[16:19] = [cx*(1-t)+gx*t, cy*(1-t)+gy*t, 0.40]
            step()
    
    # DESCEND
    set_cam('track')
    for i in range(30):
        t = (i+1)/30
        d.ctrl[16:19] = np.array([gx,gy,0.35])*(1-t)+np.array([gx,gy,0.30])*t
        step()
    
    # CURL
    set_cam('closeup')
    for i in range(150):
        t = (i+1)/150
        d.ctrl[:16] = np.zeros(16)*(1-t) + GRIP*t
        d.ctrl[16:19] = [gx,gy,0.30]
        step()
    set_hand_alpha(0.3)  # hand transparent — see ball inside curled fingers
    
    ball_z = d.xpos[B[name]][2]; print(f"z={ball_z:.3f}", end=" ")
    
    # SCOOP UP
    set_cam('track')
    for i in range(80):
        t = (i+1)/80
        d.ctrl[16:19] = np.array([gx,gy,0.30])*(1-t)+np.array([gx,gy,0.40])*t
        d.ctrl[:16] = GRIP
        step()
    
    lifted = d.xpos[B[name]][2] > 0.28
    print(f"→{'LIFT' if lifted else 'FAIL'}", end=" ")
    
    if lifted:
        bx, by = bin_xy[0]+BIN_OFFSET, bin_xy[1]
        
        # CARRY to bin area
        set_cam('god')
        for i in range(30):
            t = (i+1)/30
            d.ctrl[16:19] = np.array([gx,gy,0.40])*(1-t)+np.array([bx,by,0.40])*t
            d.ctrl[:16] = GRIP; step()
        
        # DESCEND — stop above bin floor
        set_cam('track')
        for i in range(12):
            t = (i+1)/12
            d.ctrl[16:19] = np.array([bx,by,0.40])*(1-t)+np.array([bx,by,0.31])*t
            d.ctrl[:16] = GRIP; step()
        
        # RELEASE — open fingers at low height
        set_cam('closeup')
        set_hand_alpha(1.0)  # restore hand opacity before releasing ball
        for i in range(30):
            t = (i+1)/30
            d.ctrl[:16] = GRIP*(1-t)+np.zeros(16)*t
            d.ctrl[16:19] = [bx,by,0.31]; step()
        
        # Wait for ball to settle in bin
        set_cam('god')
        for _ in range(30): st(3); rec()
        
        print("SORTED", end="")
        
        # RETURN — lift high above bin first, THEN move away
        for i in range(10):
            t = (i+1)/10
            d.ctrl[16:19] = [bx,by,0.31*(1-t)+0.48*t]
            step()
        set_cam('wide')
        for i in range(15):
            t = (i+1)/15; cx, cy = d.ctrl[16], d.ctrl[17]
            d.ctrl[16:19] = np.array([cx,cy,0.48])*(1-t)+np.array([G_OFFSET,0.0,0.48])*t
            step()
    else:
        d.ctrl[18] = 0.40  # safe z
        for i in range(15):
            t = (i+1)/15; cx, cy = d.ctrl[16], d.ctrl[17]
            d.ctrl[16:19] = np.array([cx,cy,0.40])*(1-t)+np.array([G_OFFSET,0.0,0.40])*t
            step()

for _ in range(10): st(2); rec()
print("\n=== Done ===")
for name, _, _, _ in BALLS:
    p = d.xpos[B[name]]
    print(f"  {name}: ({p[0]:.2f},{p[1]:.2f},{p[2]:.3f})")

if wr:
    wr.close()
    sz = Path(str(OUT/"demo.mp4")).stat().st_size / 1024
    print(f"Video: {OUT/'demo.mp4'} ({sz:.0f} KB)")

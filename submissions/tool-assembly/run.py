#!/usr/bin/env python3
"""Two-hand hammering: LH nail, RH hammer. With rotation correction + camera tracking."""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path
import numpy as np
if sys.platform == 'win32': os.environ['MUJOCO_GL'] = 'glfw'
else: os.environ['MUJOCO_GL'] = 'egl'
import mujoco

ROOT = Path(__file__).resolve().parent; SCENE = ROOT / "scene.xml"
parser = argparse.ArgumentParser()
parser.add_argument('--record', type=str, default='demo.mp4')
parser.add_argument('--no-video', action='store_true')
args = parser.parse_args()
m = mujoco.MjModel.from_xml_path(str(SCENE)); d = mujoco.MjData(m)
print(f"Scene: {m.nbody}b {m.njnt}j {m.nu}a nq={m.nq}")
d.qpos[2]=0.32; d.qpos[21]=0.32; mujoco.mj_forward(m,d)

LP=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'lh_palm')
RP=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'rh_palm')
NB=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'nail')

FO=np.array([0.1,0.,0.1,0.1,0.1,0.,0.1,0.1,0.1,0.,0.1,0.1,0.5,1.0,0.5,0.1])
FC=np.array([1.2,0.,1.8,1.7,1.2,0.,1.8,1.7,1.2,0.,1.7,1.7,1.8,0.3,1.9,1.5])

H,W=480,640; RE=2
CP={'wide':(135,-65,1.60,0.22),'god':(135,-70,1.20,0.22),'close':(135,-60,0.50,0.27)}
cam=mujoco.MjvCamera(); cam.type=0
def sc(n):
    if n in CP: a,e,d,l=CP[n]; cam.azimuth=a; cam.elevation=e; cam.distance=d; cam.lookat=[0,0,l]
wr=None; fc=0
if not args.no_video:
    import imageio; ren=mujoco.Renderer(m,H,W)
    wr=imageio.get_writer(args.record,fps=30,codec='libx264',pixelformat='yuv420p'); mujoco.GLContext(W,H).make_current()
def rec():
    global fc
    if not wr: return; fc+=1
    if fc%RE: return
    cam.lookat=d.xpos[NB].copy(); ren.update_scene(d,cam); wr.append_data(ren.render().copy())

plh=False; prh=False
LO=np.array([0.01,-0.05,-0.04]); RO=np.array([0.013,0.05,-0.05])
LQ=np.array([0.707,0.,0.707,0.]); RQ=np.array([0.707,0.,0.707,0.])
NP=np.array([0.05,0.10,0.255]); HP=np.array([0.05,-0.10,0.255]); TP=np.array([0.35,0.,0.27])
LGX=NP[:2]-LO[:2]; LGZ=NP[2]-LO[2]-0.02
LPX=TP[:2]-LO[:2]-np.array([0.035,0.]); LPZ=TP[2]-LO[2]-0.02-0.035
RGX=HP[:2]-RO[:2]; RGZ=HP[2]-RO[2]-0.02
RSX=TP[:2]-RO[:2]-np.array([0.053,0.]); RSZ=TP[2]-RO[2]-0.02
RST=np.array([RSX[0],RSX[1],RSZ]); RRA=RST+np.array([0.,0.,0.12])

_sc=0
def step(n=1):
    global _sc
    for _ in range(n):
        _sc+=1
        if plh:
            p=d.xpos[LP]; q=d.xquat[LP]; wo=np.zeros(3); mujoco.mju_rotVecQuat(wo,LO,q)
            d.qpos[38:41]=p+wo; mujoco.mju_mulQuat(d.qpos[41:45],q,LQ); d.qvel[38:44]=0
        if prh:
            p=d.xpos[RP]; q=d.xquat[RP]; wo=np.zeros(3); mujoco.mju_rotVecQuat(wo,RO,q)
            d.qpos[45:48]=p+wo; mujoco.mju_mulQuat(d.qpos[48:52],q,RQ); d.qvel[44:50]=0
        mujoco.mj_step(m,d); rec()

def lerp(a,b,t): return a+(b-a)*t

print("\n"+"="*55); print("  🔨  Two-hand hammering"); print("="*55)
d.ctrl[3:19]=FO; d.ctrl[22:38]=FO; d.ctrl[0:3]=[0,0,0.38]; d.ctrl[19:22]=[0,0,0.38]
sc('wide'); step(30); print("[1/9] Ready")
sc('god')
for i in range(60): t=(i+1)/60; d.ctrl[19]=lerp(0,LGX[0],t); d.ctrl[20]=lerp(0,LGX[1],t); step()
step(10)
for i in range(60): t=(i+1)/60; d.ctrl[0]=lerp(0,RGX[0],t); d.ctrl[1]=lerp(0,RGX[1],t); step()
step(10); print("[2/9] Positioned")
for i in range(40): t=(i+1)/40; d.ctrl[21]=lerp(0.38,LGZ,t); step()
step(10)
for i in range(40): t=(i+1)/40; d.ctrl[2]=lerp(0.38,RGZ,t); step()
step(15); print("[3/9] Lowered")
plh=True; prh=True; step(5)
for i in range(80): t=(i+1)/80; d.ctrl[3:19]=lerp(FO,FC,t); d.ctrl[22:38]=lerp(FO,FC,t); step()
step(20); print("[4/9] Grasped")
for i in range(25): t=(i+1)/25; d.ctrl[21]=lerp(LGZ,0.42,t); step()
step(10)
for i in range(25): t=(i+1)/25; d.ctrl[2]=lerp(RGZ,0.42,t); step()
step(10); print("[5/9] Lifted")
for i in range(80): t=(i+1)/80; d.ctrl[19]=lerp(LGX[0],LPX[0],t); d.ctrl[20]=lerp(LGX[1],LPX[1],t); step()
step(15)
for i in range(40): t=(i+1)/40; d.ctrl[21]=lerp(0.42,LPZ,t); step()
step(25); nh=d.xpos[NB][0]+0.035; print(f"[6/9] Nail at target: head_x={nh:.3f}")
for i in range(80): t=(i+1)/80; d.ctrl[0]=lerp(RGX[0],RST[0],t); d.ctrl[1]=lerp(RGX[1],RST[1],t); d.ctrl[2]=lerp(0.42,RST[2]+0.06,t); step()
step(15)
for i in range(25): t=(i+1)/25; d.ctrl[2]=lerp(RST[2]+0.06,RST[2],t); step()
step(20); hf=d.xpos[mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'hammer')][0]+0.053; nh=d.xpos[NB][0]+0.035
print(f"[7/9] Aligned: face_x={hf:.3f}  nail_head_x={nh:.3f}")
sc('close'); print("[8/9] Hammering...")
nd=0.; iz=LPZ
for s in range(4):
    for i in range(15): t=(i+1)/15; d.ctrl[2]=lerp(RST[2],RRA[2],t); step()
    step(8)
    for i in range(5): t=(i+1)/5; d.ctrl[2]=lerp(RRA[2],RST[2],t); step()
    nd+=0.003
    for i in range(3): t=(i+1)/3; d.ctrl[21]=lerp(iz,iz-nd,t); step()
    step(10); print(f"  Strike {s+1}/4 depth: {nd*1000:.0f}mm")
for i in range(12): t=(i+1)/12; d.ctrl[2]=lerp(RST[2],RRA[2],t); step()
step(6); nd+=0.005
for i in range(3): t=(i+1)/3; d.ctrl[21]=lerp(iz-0.012,iz-nd,t); step()
for i in range(3): t=(i+1)/3; d.ctrl[2]=lerp(RRA[2],RST[2]-0.003,t); step()
step(15); print(f"  Final depth: {nd*1000:.0f}mm")
sc('god'); plh=False; prh=False; step(5)
for i in range(15): t=(i+1)/15; d.ctrl[2]=lerp(RST[2],RST[2]+0.15,t); d.ctrl[21]=lerp(iz-nd,0.42,t); step()
step(10)
for i in range(30): t=(i+1)/30; d.ctrl[3:19]=lerp(FC,FO,t); d.ctrl[22:38]=lerp(FC,FO,t); step()
step(10); print("[9/9] Released")
for i in range(20): t=(i+1)/20; d.ctrl[0:3]=lerp(np.array([RST[0],RST[1],RST[2]+0.15]),np.array([0,0,0.40]),t); d.ctrl[19:22]=lerp(np.array([LPX[0],LPX[1],0.42]),np.array([0,0,0.40]),t); step()
step(15); print("✅ Done"); print(f"Steps: {_sc} → ~{(_sc//RE)/30:.0f}s video")
if wr: wr.close(); del ren

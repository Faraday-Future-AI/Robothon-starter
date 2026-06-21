"""Isolate instability: needle settling, then finger curl with boosted gain."""
import sys
import numpy as np
import mujoco
from src.env.robot import build_scene_model, PANDA_JOINTS, ALLEGRO_JOINTS, ALLEGRO_OPEN, ALLEGRO_CLOSE

def mk():
    m = build_scene_model(); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    return m, d

def amap_of(m):
    a = {}
    for i in range(m.nu):
        jid = int(m.actuator_trnid[i][0]); jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if jn: a[jn] = i
    return a

def find_nan_dof(m, d):
    for j in range(m.nv):
        if not np.isfinite(d.qacc[j]):
            # which body owns this dof?
            return j
    return -1

# --- Test A: needle + tissue settle, no control ---
print("=== Test A: free settle 1000 steps ===")
m, d = mk()
a = amap_of(m)
for jn in PANDA_JOINTS + ALLEGRO_JOINTS:
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
    d.ctrl[a[jn]] = float(d.qpos[int(m.jnt_qposadr[jid])])
ok = True
for k in range(1000):
    mujoco.mj_step(m, d)
    if not np.isfinite(d.qpos).all():
        print(f"  NaN at step {k}, dof {find_nan_dof(m,d)}"); ok = False; break
print("  settle OK" if ok else "  settle UNSTABLE")
nb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "needle")
print("  needle z after settle:", round(float(d.xpos[nb][2]),3))

# --- Test B: boost gains, fingers close, arm held at home ---
for KP, KV in [(5.0,0.0),(10.0,0.5),(20.0,2.0)]:
    print(f"=== Test B: KP={KP} KV={KV} finger curl ===")
    m, d = mk(); a = amap_of(m)
    for jn, i in a.items():
        if jn.startswith("hand_"):
            m.actuator_gainprm[i][0] = KP
            m.actuator_biasprm[i][1] = -KP
            m.actuator_biasprm[i][2] = -KV
    for jn in PANDA_JOINTS + ALLEGRO_JOINTS:
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        d.ctrl[a[jn]] = float(d.qpos[int(m.jnt_qposadr[jid])])
    for jn, v in ALLEGRO_CLOSE.items():
        d.ctrl[a[jn]] = v
    ok = True
    for k in range(800):
        mujoco.mj_step(m, d)
        if not np.isfinite(d.qpos).all():
            print(f"  NaN at step {k}, dof {find_nan_dof(m,d)}"); ok = False; break
    if ok:
        ff = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "hand_ffj2")
        print(f"  stable. ffj2 reached {d.qpos[int(m.jnt_qposadr[ff])]:.2f} (target {ALLEGRO_CLOSE['hand_ffj2']})")

"""Measure, in PALM-LOCAL coordinates, where the fingertips converge when the
hand closes to ALLEGRO_CLOSE.  The grasp_center site must be placed exactly
there so IK puts the needle at the finger closure point.  Arm is held at home;
only fingers move, so contact with nothing — pure kinematic measurement.
"""
import numpy as np, mujoco
from src.env.robot import build_scene_model, ALLEGRO_OPEN, ALLEGRO_CLOSE

m = build_scene_model()
d = mujoco.MjData(m)
d.qpos[:] = m.key_qpos[0] if m.nkey else d.qpos
amap = {}
for i in range(m.nu):
    jid = int(m.actuator_trnid[i][0]); jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)
    if jn: amap[jn] = i

# Drive fingers to CLOSE (arm stays at home ctrl)
for jn in amap:
    if jn.startswith("hand_"):
        d.ctrl[amap[jn]] = ALLEGRO_CLOSE.get(jn, 0.0)
for _ in range(1500):
    mujoco.mj_step(m, d)

palm_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand_palm")
palm_pos = d.xpos[palm_bid].copy()
palm_mat = d.xmat[palm_bid].reshape(3, 3).copy()

# fingertip distal bodies
tips = ["hand_ff_distal", "hand_mf_distal", "hand_rf_distal", "hand_th_distal"]
world_pts = []
print("=== fingertip world + palm-local positions (CLOSE) ===")
for t in tips:
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, t)
    if bid < 0:
        print("  missing", t); continue
    wp = d.xpos[bid].copy()
    local = palm_mat.T @ (wp - palm_pos)
    world_pts.append(wp)
    print(f"  {t}: world={np.round(wp,3)} palm_local={np.round(local,4)}")

# thumb + index + middle convergence (the opposing grasp)
key = []
for t in ["hand_th_distal", "hand_ff_distal", "hand_mf_distal"]:
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, t)
    if bid >= 0: key.append(d.xpos[bid].copy())
center = np.mean(key, axis=0)
local_center = palm_mat.T @ (center - palm_pos)
print(f"\nthumb+ff+mf centroid: world={np.round(center,3)} PALM_LOCAL={np.round(local_center,4)}")

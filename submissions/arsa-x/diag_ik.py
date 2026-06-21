"""Calibrate + test an IK-based grasp of the needle."""
import numpy as np
import mujoco
from src.env.robot import build_scene_model, PANDA_JOINTS, ALLEGRO_JOINTS, ALLEGRO_OPEN, ALLEGRO_CLOSE
from src.control.ik import ArmIK

m = build_scene_model()
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)

def bid(n): return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
def sid(n): return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n)

needle_bid = bid("needle")
sgrasp = sid("grasp_center")

amap = {}
for i in range(m.nu):
    jid = int(m.actuator_trnid[i][0])
    jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)
    if jn: amap[jn] = i

def set_ctrl(name, val):
    if name in amap: d.ctrl[amap[name]] = val

for jn in PANDA_JOINTS + ALLEGRO_JOINTS:
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
    if jid >= 0:
        set_ctrl(jn, float(d.qpos[int(m.jnt_qposadr[jid])]))

ik = ArmIK(m, d, "grasp_center", damping=0.04, max_step=0.08)
needle_pos = d.xpos[needle_bid].copy()
print("needle pos:", needle_pos)

for jn, v in ALLEGRO_OPEN.items():
    set_ctrl(jn, v)

# Seed: fold the arm forward + down over the table.
seed = {"joint1": 0.0, "joint2": 0.5, "joint3": 0.0, "joint4": -2.0,
        "joint5": 0.0, "joint6": 2.5, "joint7": 0.8}

# Downward grasp orientation candidates (quaternion w,x,y,z) - try a few.
# We want grasp_center's approach so fingers come from above.
quat_candidates = {
    "none": None,
    "down1": np.array([0.0, 1.0, 0.0, 0.0]),
    "down2": np.array([0.707, 0.707, 0.0, 0.0]),
    "down3": np.array([0.5, 0.5, 0.5, 0.5]),
}

above = needle_pos + np.array([0.0, 0.0, 0.10])
for label, q in quat_candidates.items():
    sol = ik.solve_qpos(above, q, seed=seed, iters=300)
    # apply kinematically to a scratch to read resulting site pose
    sc = mujoco.MjData(m); sc.qpos[:] = d.qpos
    for jn, v in sol.items():
        sc.qpos[int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)])] = v
    mujoco.mj_forward(m, sc)
    err = np.linalg.norm(above - sc.site_xpos[sgrasp]) * 1000
    xmat = sc.site_xmat[sgrasp].reshape(3, 3)
    print(f"quat={label:6s} err={err:6.1f}mm  site_x_axis(world)={np.round(xmat[:,0],2)} site_z_axis={np.round(xmat[:,2],2)}")

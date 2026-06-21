"""Full dynamic IK grasp test: approach -> descend -> close -> lift."""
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
def set_ctrl(n, v):
    if n in amap: d.ctrl[amap[n]] = v
def get_q(jn):
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
    return float(d.qpos[int(m.jnt_qposadr[jid])])

for jn in PANDA_JOINTS + ALLEGRO_JOINTS:
    set_ctrl(jn, get_q(jn))
for jn, v in ALLEGRO_OPEN.items():
    set_ctrl(jn, v)

ik = ArmIK(m, d, "grasp_center", damping=0.04)
needle0 = d.xpos[needle_bid].copy()
seed = {"joint1": 0.0, "joint2": 0.5, "joint3": 0.0, "joint4": -2.0,
        "joint5": 0.0, "joint6": 2.5, "joint7": 0.8}

def contacts_with_needle():
    res = []
    for i in range(d.ncon):
        c = d.contact[i]
        g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
        g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
        if "needle" in g1 or "needle" in g2:
            if "table" not in g1 and "table" not in g2:
                res.append((g1, g2))
    return res

def drive_arm_to(sol, hand_pose, nsteps, label):
    start = {jn: d.ctrl[amap[jn]] for jn in PANDA_JOINTS}
    hstart = {jn: d.ctrl[amap[jn]] for jn in ALLEGRO_JOINTS}
    for k in range(nsteps):
        a = (k + 1) / nsteps
        for jn in PANDA_JOINTS:
            set_ctrl(jn, start[jn] + (sol[jn] - start[jn]) * a)
        if hand_pose is not None:
            for jn in ALLEGRO_JOINTS:
                tv = hand_pose.get(jn, hstart.get(jn, 0.0))
                set_ctrl(jn, hstart[jn] + (tv - hstart[jn]) * a)
        mujoco.mj_step(m, d)
    nz = d.xpos[needle_bid][2]
    print(f"[{label}] grasp_err={ik.position_error(target)*1000:5.1f}mm needle_z={nz:.3f} "
          f"finger_contacts={len(contacts_with_needle())}")

# 1. Approach above needle
target = needle0 + np.array([0.0, 0.0, 0.10])
sol = ik.solve_qpos(target, None, seed=seed, iters=300)
drive_arm_to(sol, ALLEGRO_OPEN, 1000, "approach")

# 2. Descend onto needle
target = needle0 + np.array([0.0, 0.0, 0.005])
sol = ik.solve_qpos(target, None, seed={jn: get_q(jn) for jn in PANDA_JOINTS}, iters=300)
drive_arm_to(sol, ALLEGRO_OPEN, 800, "descend")
print("  contacts at bottom:", contacts_with_needle())

# 3. Close fingers
drive_arm_to(sol, ALLEGRO_CLOSE, 600, "close")
print("  contacts after close:", contacts_with_needle())

# 4. Lift
target = needle0 + np.array([0.0, 0.0, 0.18])
sol = ik.solve_qpos(target, None, seed={jn: get_q(jn) for jn in PANDA_JOINTS}, iters=300)
drive_arm_to(sol, ALLEGRO_CLOSE, 1000, "lift")

lifted = d.xpos[needle_bid][2] - needle0[2]
print(f"\nRESULT: needle lifted by {lifted*1000:.1f} mm  (start_z={needle0[2]:.3f} end_z={d.xpos[needle_bid][2]:.3f})")
print("GRASP", "SUCCESS" if lifted > 0.05 else "FAILED")

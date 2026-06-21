"""Find where fingertips converge when closing, relative to grasp_center site + palm."""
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
palm_bid = bid("hand_palm")

amap = {}
for i in range(m.nu):
    jid = int(m.actuator_trnid[i][0]); jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)
    if jn: amap[jn] = i

# Boost hand actuator stiffness (menagerie ships kp=1 which cannot curl).
# KP=5 is the stability ceiling: higher values cause contact NaNs.
KP, KV = 5.0, 0.0
for jn, i in amap.items():
    if jn.startswith("hand_"):
        m.actuator_gainprm[i][0] = KP
        m.actuator_biasprm[i][0] = 0.0
        m.actuator_biasprm[i][1] = -KP
        m.actuator_biasprm[i][2] = -KV
print("boosted hand kp->", KP)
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
seed = {"joint1":0.0,"joint2":0.5,"joint3":0.0,"joint4":-2.0,"joint5":0.0,"joint6":2.5,"joint7":0.8}

# Move above + descend with open hand
target = needle0 + np.array([0,0,0.10])
sol = ik.solve_qpos(target, None, seed=seed, iters=300)
for jn in PANDA_JOINTS: set_ctrl(jn, sol[jn])
for _ in range(1200): mujoco.mj_step(m, d)
target = needle0 + np.array([0,0,0.005])
sol = ik.solve_qpos(target, None, seed={jn:get_q(jn) for jn in PANDA_JOINTS}, iters=300)
for jn in PANDA_JOINTS: set_ctrl(jn, sol[jn])
for _ in range(800): mujoco.mj_step(m, d)

tips = ["hand_ff_tip","hand_mf_tip","hand_rf_tip","hand_th_tip"]
def report(label):
    palm = d.xpos[palm_bid]; R = d.xmat[palm_bid].reshape(3,3)
    print(f"--- {label} ---")
    print(f"  grasp_center(world)={np.round(d.site_xpos[sgrasp],3)} needle={np.round(d.xpos[needle_bid],3)}")
    pts = []
    for t in tips:
        p = d.xpos[bid(t)]; pts.append(p)
        local = R.T @ (p - palm)
        print(f"  {t:14s} world={np.round(p,3)} palm_local={np.round(local,3)}")
    # pinch midpoint between thumb and index/middle
    th = d.xpos[bid('hand_th_tip')]; ff = d.xpos[bid('hand_ff_tip')]; mf = d.xpos[bid('hand_mf_tip')]
    mid = (th + 0.5*(ff+mf)) / 2.0
    print(f"  PINCH midpoint(world)={np.round(mid,3)} palm_local={np.round(R.T@(mid-palm),3)}")

report("open @ bottom")
# gradually close to a pinch (index+middle+thumb), not full fist
PINCH = dict(ALLEGRO_OPEN)
PINCH.update({"hand_ffj1":0.9,"hand_ffj2":0.7,"hand_ffj3":0.6,
              "hand_mfj1":0.9,"hand_mfj2":0.7,"hand_mfj3":0.6,
              "hand_thj0":0.9,"hand_thj1":0.5,"hand_thj2":0.7,"hand_thj3":0.8})
for jn,v in PINCH.items(): set_ctrl(jn, v)
for _ in range(800): mujoco.mj_step(m, d)
report("pinch-closed @ bottom")

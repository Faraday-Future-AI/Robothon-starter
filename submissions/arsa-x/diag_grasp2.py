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

# Pinch pose used to calibrate the grasp_center site (thumb + index + middle).
PINCH = dict(ALLEGRO_OPEN)
PINCH.update({"hand_ffj1": 0.9, "hand_ffj2": 0.7, "hand_ffj3": 0.6,
              "hand_mfj1": 0.9, "hand_mfj2": 0.7, "hand_mfj3": 0.6,
              "hand_thj0": 0.9, "hand_thj1": 0.5, "hand_thj2": 0.7, "hand_thj3": 0.8})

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

def needle_grip_force():
    """Sum normal contact force from FINGER geoms onto the needle."""
    finger_n, tissue_n = 0.0, 0.0
    f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
        g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
        if "needle" not in g1 and "needle" not in g2:
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        other = g2 if "needle" in g1 else g1
        if "tissue" in other:
            tissue_n += abs(f6[0])
        elif "table" not in other:
            finger_n += abs(f6[0])  # finger or unnamed fingertip geom
    return finger_n, tissue_n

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
    ff, tn = needle_grip_force()
    print(f"[{label}] grasp_err={ik.position_error(target)*1000:5.1f}mm needle_z={nz:.3f} "
          f"finger_contacts={len(contacts_with_needle())} finger_N={ff:6.2f} tissue_N={tn:6.2f}")

# 0. Let the needle settle onto the tissue first, then read its real pose.
for _ in range(1500):
    mujoco.mj_step(m, d)
needle_rest = d.xpos[needle_bid].copy()
print(f"needle settled at {np.round(needle_rest,3)} (was {np.round(needle0,3)})")

# 1. Approach above needle
target = needle_rest + np.array([0.0, 0.0, 0.10])
sol = ik.solve_qpos(target, None, seed=seed, iters=300)
drive_arm_to(sol, ALLEGRO_OPEN, 1000, "approach")

# 2. Descend onto needle (re-read live needle pos in case it shifted)
needle_live = d.xpos[needle_bid].copy()
target = needle_live + np.array([0.0, 0.0, 0.0])
sol = ik.solve_qpos(target, None, seed={jn: get_q(jn) for jn in PANDA_JOINTS}, iters=300)
drive_arm_to(sol, ALLEGRO_OPEN, 800, "descend")
print("  contacts at bottom:", contacts_with_needle())

# 3. Close fingers
drive_arm_to(sol, PINCH, 600, "close")
print("  contacts after close:", contacts_with_needle())

# Render the closed state from two angles so we can see finger/needle alignment
import os, imageio.v2 as imageio
os.makedirs("outputs", exist_ok=True)
renderer = mujoco.Renderer(m, height=700, width=900)
for az, el, tag in [(120, -20, "a"), (210, -10, "b")]:
    cam = mujoco.MjvCamera()
    cam.lookat[:] = d.xpos[needle_bid]
    cam.distance = 0.28; cam.azimuth = az; cam.elevation = el
    renderer.update_scene(d, cam)
    imageio.imwrite(f"outputs/diag_closed_{tag}.png", renderer.render())
print("saved outputs/diag_closed_a.png, _b.png")

# 4. Lift
needle_grasped_z = d.xpos[needle_bid][2]
target = needle_live + np.array([0.0, 0.0, 0.18])
sol = ik.solve_qpos(target, None, seed={jn: get_q(jn) for jn in PANDA_JOINTS}, iters=300)
drive_arm_to(sol, PINCH, 1000, "lift")

lifted = d.xpos[needle_bid][2] - needle_grasped_z
print(f"\nRESULT: needle lifted by {lifted*1000:.1f} mm  (grasp_z={needle_grasped_z:.3f} end_z={d.xpos[needle_bid][2]:.3f})")
print("GRASP", "SUCCESS" if lifted > 0.05 else "FAILED")

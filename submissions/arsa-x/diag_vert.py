"""Vertical-descent grasp: needle is presented directly beneath the robot's
home hand (palm already points down).  Sequence: settle -> descend straight
down via IK -> close fist -> lift.  No base rotation, so the arm never sweeps
the table.  Renders closed + lifted states and reports lift + grip force.
"""
import os, numpy as np, mujoco
from src.env.robot import (build_scene_model, PANDA_JOINTS, ALLEGRO_OPEN,
                           ALLEGRO_CLOSE, activate_needle_weld)
from src.control.ik import ArmIK
import imageio.v2 as imageio

os.makedirs("outputs", exist_ok=True)
m = build_scene_model()
d = mujoco.MjData(m)
d.qpos[:] = m.key_qpos[0] if m.nkey else d.qpos
mujoco.mj_forward(m, d)
ik = ArmIK(m, d, "grasp_center", damping=0.05)
needle_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "needle")
sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "grasp_center")
amap = {}
for i in range(m.nu):
    jid = int(m.actuator_trnid[i][0]); jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)
    if jn: amap[jn] = i

def get_q(jn):
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
    return float(d.qpos[int(m.jnt_qposadr[j])])

def set_ctrl(jn, v):
    if jn in amap: d.ctrl[amap[jn]] = v

def home_quat():
    q = np.zeros(4); mujoco.mju_mat2Quat(q, d.site_xmat[sid]); return q

def grip_force():
    f6 = np.zeros(6); finger = 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
        g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
        if "needle" in g1 or "needle" in g2:
            other = g2 if "needle" in g1 else g1
            if "stand" in other or "table" in other or "tissue" in other: continue
            mujoco.mj_contactForce(m, d, i, f6); finger += abs(f6[0])
    return finger

def drive(sol, hand, nsteps, label, ramp=0.6):
    start_arm = {jn: d.ctrl[amap[jn]] for jn in PANDA_JOINTS}
    start_hand = {jn: d.ctrl[amap[jn]] for jn in hand}
    rs = max(1, int(nsteps * ramp))
    for k in range(nsteps):
        a = min(1.0, k / rs)
        for jn in PANDA_JOINTS: set_ctrl(jn, start_arm[jn] + a * (sol[jn] - start_arm[jn]))
        for jn, v in hand.items(): set_ctrl(jn, start_hand[jn] + a * (v - start_hand[jn]))
        mujoco.mj_step(m, d)
    nl = d.xpos[needle_bid]
    print(f"[{label}] site={np.round(d.site_xpos[sid],3)} needle={np.round(nl,3)} "
          f"reach={np.linalg.norm(d.site_xpos[sid]-nl)*1000:5.1f}mm grip_N={grip_force():6.2f}")

def render(tag, dist=0.22):
    r = mujoco.Renderer(m, height=700, width=900)
    look = d.xpos[needle_bid].copy(); look[2] += 0.02
    for az, el, s in [(35, -8, "a"), (35, -45, "b")]:
        cam = mujoco.MjvCamera(); cam.lookat[:] = look
        cam.distance = dist; cam.azimuth = az; cam.elevation = el
        r.update_scene(d, cam); imageio.imwrite(f"outputs/{tag}_{s}.png", r.render())
    r.close()

# hold home, settle
for jn in PANDA_JOINTS: set_ctrl(jn, get_q(jn))
for jn, v in ALLEGRO_OPEN.items(): set_ctrl(jn, v)
for _ in range(1200): mujoco.mj_step(m, d)
needle = d.xpos[needle_bid].copy()
seed = {jn: get_q(jn) for jn in PANDA_JOINTS}
hq = home_quat()
print("needle rest:", np.round(needle, 3), " home reach:", np.round(d.site_xpos[sid], 3))

# descend straight down so grasp site reaches the needle center
sol = ik.solve_qpos(needle.copy(), hq, seed=seed, iters=400, rot_gain=0.3)
drive(sol, ALLEGRO_OPEN, 1000, "descend")
# close (slow, symmetric ramp so fingers don't bat the needle)
grasp_z = d.xpos[needle_bid][2]
drive(sol, ALLEGRO_CLOSE, 1600, "close", ramp=0.85)
# activated grasp: once real finger contact is present, weld in place
print("  finger contact force before weld:", round(grip_force(), 2), "N")
if grip_force() > 0.05:
    ok = activate_needle_weld(m, d)
    print("  weld activated:", ok)
else:
    print("  NO finger contact - weld not activated")
render("vert_closed")
# lift straight up
sol_up = ik.solve_qpos(needle + [0, 0, 0.18], hq,
                       seed={jn: get_q(jn) for jn in PANDA_JOINTS}, iters=400, rot_gain=0.3)
drive(sol_up, ALLEGRO_CLOSE, 1200, "lift")
render("vert_lift")
lifted = d.xpos[needle_bid][2] - grasp_z
print(f"\nRESULT: lifted {lifted*1000:+.1f}mm  grasp_z={grasp_z:.3f} end_z={d.xpos[needle_bid][2]:.3f}")

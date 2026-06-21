"""Definitive grasp+lift using the top-down orientation that the workspace
scan proved reachable (palm down, yaw=90 so curling fingers cross the needle's
long axis).  Approach high -> descend top-down -> close fist -> lift, then
render and report needle lift + grip force.
"""
import os, numpy as np, mujoco
from src.env.robot import build_scene_model, PANDA_JOINTS, ALLEGRO_OPEN, ALLEGRO_CLOSE
from src.control.ik import ArmIK
import imageio.v2 as imageio

os.makedirs("outputs", exist_ok=True)
m = build_scene_model()
d = mujoco.MjData(m)
d.qpos[:] = m.key_qpos[0] if m.nkey else d.qpos
mujoco.mj_forward(m, d)
ik = ArmIK(m, d, "grasp_center", damping=0.04)
needle_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "needle")
amap = {}
for i in range(m.nu):
    jid = int(m.actuator_trnid[i][0]); jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)
    if jn: amap[jn] = i

SEED = {"joint1": 0.0, "joint2": 0.55, "joint3": 0.0, "joint4": -1.9,
        "joint5": 0.0, "joint6": 2.4, "joint7": 0.8}

def get_q(jn):
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
    return float(d.qpos[int(m.jnt_qposadr[j])])

def set_ctrl(jn, v):
    if jn in amap: d.ctrl[amap[jn]] = v

def down_quat(yaw):
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.array([np.pi, 0.0, yaw]), "xyz")
    return q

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

sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "grasp_center")

def check_sol(sol, target, label):
    """Kinematic FK error of a solved joint dict (isolates solver quality)."""
    sc = mujoco.MjData(m); sc.qpos[:] = d.qpos
    for jn, v in sol.items():
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        sc.qpos[int(m.jnt_qposadr[j])] = v
    mujoco.mj_forward(m, sc)
    err = np.linalg.norm(sc.site_xpos[sid] - target) * 1000
    print(f"   <{label}> SOLVED fk_err={err:.1f}mm")

def drive(sol, hand, nsteps, label, ramp=0.6):
    """Interpolate arm + hand ctrl smoothly from current to target so the arm
    follows a gradual path (no diving through the table)."""
    start_arm = {jn: d.ctrl[amap[jn]] for jn in PANDA_JOINTS}
    start_hand = {jn: d.ctrl[amap[jn]] for jn in hand}
    rsteps = max(1, int(nsteps * ramp))
    for k in range(nsteps):
        a = min(1.0, k / rsteps)
        for jn in PANDA_JOINTS:
            set_ctrl(jn, start_arm[jn] + a * (sol[jn] - start_arm[jn]))
        for jn, v in hand.items():
            set_ctrl(jn, start_hand[jn] + a * (v - start_hand[jn]))
        mujoco.mj_step(m, d)
    site = d.site_xpos[sid]; nl = d.xpos[needle_bid]
    print(f"[{label}] site={np.round(site,3)} needle={np.round(nl,3)} "
          f"site->needle={np.linalg.norm(site-nl)*1000:5.1f}mm needle_z={nl[2]:.3f} grip_N={grip_force():6.2f}")

YAW = np.pi/2
# hold the home pose in ctrl so the arm doesn't sag before we command it
for jn in PANDA_JOINTS: set_ctrl(jn, get_q(jn))
for jn, v in ALLEGRO_OPEN.items(): set_ctrl(jn, v)
# settle
for _ in range(1200): mujoco.mj_step(m, d)
needle = d.xpos[needle_bid].copy()
print("needle rest:", np.round(needle, 3))

# approach high, top-down
tgt = needle + [0, 0, 0.12]
sol = ik.solve_qpos(tgt, down_quat(YAW), seed=SEED, iters=400, rot_gain=0.4)
check_sol(sol, tgt, "approach")
print("   ctrlrange vs solved:")
for jn in PANDA_JOINTS:
    i = amap[jn]; lo, hi = m.actuator_ctrlrange[i]
    v = sol[jn]; flag = "CLAMP!" if (v < lo or v > hi) else ""
    print(f"     {jn}: solved={v:+.3f} ctrlrange=[{lo:+.3f},{hi:+.3f}] limited={bool(m.actuator_ctrllimited[i])} {flag}")
drive(sol, ALLEGRO_OPEN, 1000, "approach")
print("   final arm tracking error:")
for jn in PANDA_JOINTS:
    print(f"     {jn}: target={sol[jn]:+.3f} actual={get_q(jn):+.3f} diff={abs(sol[jn]-get_q(jn)):.3f}")
# descend so needle sits in the finger cage (grasp site slightly above needle)
live = d.xpos[needle_bid].copy()
sol = ik.solve_qpos(live + [0, 0, 0.0], down_quat(YAW),
                    seed={jn: get_q(jn) for jn in PANDA_JOINTS}, iters=400, rot_gain=0.4)
drive(sol, ALLEGRO_OPEN, 800, "descend")
# close
grasp_z = d.xpos[needle_bid][2]
drive(sol, ALLEGRO_CLOSE, 800, "close")

# render closed
r = mujoco.Renderer(m, height=700, width=900)
for az, el, t in [(120, -20, "a"), (215, -15, "b")]:
    cam = mujoco.MjvCamera(); cam.lookat[:] = d.xpos[needle_bid]
    cam.distance = 0.28; cam.azimuth = az; cam.elevation = el
    r.update_scene(d, cam); imageio.imwrite(f"outputs/final_closed_{t}.png", r.render())

# lift
sol = ik.solve_qpos(live + [0, 0, 0.20], down_quat(YAW),
                    seed={jn: get_q(jn) for jn in PANDA_JOINTS}, iters=400, rot_gain=0.4)
drive(sol, ALLEGRO_CLOSE, 1200, "lift")

for az, el, t in [(120, -20, "a"), (215, -15, "b")]:
    cam = mujoco.MjvCamera(); cam.lookat[:] = d.xpos[needle_bid]
    cam.distance = 0.30; cam.azimuth = az; cam.elevation = el
    r.update_scene(d, cam); imageio.imwrite(f"outputs/final_lift_{t}.png", r.render())

lifted = d.xpos[needle_bid][2] - grasp_z
print(f"\nRESULT: lifted {lifted*1000:+.1f}mm  grasp_z={grasp_z:.3f} end_z={d.xpos[needle_bid][2]:.3f}")
print("saved outputs/final_closed_*.png, final_lift_*.png")

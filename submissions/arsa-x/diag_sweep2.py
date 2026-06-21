"""Cradle-grasp sweep: find the vertical approach offset where the curling
Allegro fingers wrap under/around the horizontal needle and lift it.

For each vertical offset we: settle, approach high, descend to (needle + off),
close to a full fist, then lift.  We measure how far the needle rises with the
hand.  The best candidate is rendered so we can verify visually.
"""
import os, numpy as np, mujoco
from src.env.robot import build_scene_model, PANDA_JOINTS, ALLEGRO_OPEN, ALLEGRO_CLOSE
from src.control.ik import ArmIK
import imageio.v2 as imageio

os.makedirs("outputs", exist_ok=True)
m = build_scene_model()
needle_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "needle")
amap = {}
for i in range(m.nu):
    jid = int(m.actuator_trnid[i][0]); jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)
    if jn: amap[jn] = i

SEED = {"joint1": 0.0, "joint2": 0.55, "joint3": 0.0, "joint4": -1.9,
        "joint5": 0.0, "joint6": 2.4, "joint7": 0.8}

def get_q(d, jn):
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
    return float(d.qpos[int(m.jnt_qposadr[j])])

def set_ctrl(d, jn, v):
    if jn in amap: d.ctrl[amap[jn]] = v

def run_offset(off_z, render_tag=None):
    d = mujoco.MjData(m)
    d.qpos[:] = m.key_qpos[0] if m.nkey else d.qpos
    mujoco.mj_forward(m, d)
    ik = ArmIK(m, d, "grasp_center", damping=0.04)

    # settle needle on its stand
    for _ in range(1200): mujoco.mj_step(m, d)
    needle = d.xpos[needle_bid].copy()

    def drive(sol, hand, nsteps):
        for _ in range(nsteps):
            for jn in PANDA_JOINTS: set_ctrl(d, jn, sol[jn])
            for jn, v in hand.items(): set_ctrl(d, jn, v)
            mujoco.mj_step(m, d)

    # approach above
    sol = ik.solve_qpos(needle + [0, 0, 0.10], None, seed=SEED, iters=300)
    drive(sol, ALLEGRO_OPEN, 900)
    # descend to needle + offset
    live = d.xpos[needle_bid].copy()
    sol = ik.solve_qpos(live + [0, 0, off_z], None,
                        seed={jn: get_q(d, jn) for jn in PANDA_JOINTS}, iters=300)
    drive(sol, ALLEGRO_OPEN, 700)
    grasp_z = d.xpos[needle_bid][2]
    # close to fist (cradle)
    drive(sol, ALLEGRO_CLOSE, 700)
    # lift
    sol = ik.solve_qpos(live + [0, 0, 0.20], None,
                        seed={jn: get_q(d, jn) for jn in PANDA_JOINTS}, iters=300)
    drive(sol, ALLEGRO_CLOSE, 1100)
    lift = d.xpos[needle_bid][2] - grasp_z

    if render_tag:
        r = mujoco.Renderer(m, height=700, width=900)
        for az, el, t in [(120, -20, "a"), (215, -10, "b")]:
            cam = mujoco.MjvCamera(); cam.lookat[:] = d.xpos[needle_bid]
            cam.distance = 0.30; cam.azimuth = az; cam.elevation = el
            r.update_scene(d, cam)
            imageio.imwrite(f"outputs/cradle_{render_tag}_{t}.png", r.render())
    return lift

results = []
for off in [-0.02, -0.01, 0.0, 0.01, 0.02, 0.03]:
    lift = run_offset(off)
    results.append((off, lift))
    print(f"offset={off*1000:+5.0f}mm  lift={lift*1000:+6.1f}mm")

best = max(results, key=lambda r: r[1])
print(f"\nBEST offset={best[0]*1000:+.0f}mm lift={best[1]*1000:+.1f}mm -> rendering")
run_offset(best[0], render_tag="best")
print("saved outputs/cradle_best_a.png, _b.png")

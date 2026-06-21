"""Empirical grasp calibration sweep.

Holds everything fixed except (a) palm approach orientation and (b) finger
close pose, then measures how far the needle is lifted.  Prints a ranked
table so we can bake the winning combination into the grasp skill.
"""
import numpy as np
import mujoco
from src.env.robot import (
    build_scene_model, PANDA_JOINTS, ALLEGRO_JOINTS, ALLEGRO_OPEN, ALLEGRO_CLOSE,
)
from src.control.ik import ArmIK


def make_model():
    m = build_scene_model()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


PINCH = dict(ALLEGRO_OPEN)
PINCH.update({"hand_ffj1": 0.9, "hand_ffj2": 0.8, "hand_ffj3": 0.7,
              "hand_mfj1": 0.9, "hand_mfj2": 0.8, "hand_mfj3": 0.7,
              "hand_thj0": 1.0, "hand_thj1": 0.6, "hand_thj2": 0.8, "hand_thj3": 0.9})

# Candidate palm orientations (quaternions wxyz). None = position-only IK.
ORIENTS = {
    "free": None,
    "down_a": np.array([0.0, 1.0, 0.0, 0.0]),
    "down_b": np.array([0.707, 0.707, 0.0, 0.0]),
    "down_c": np.array([0.707, 0.0, 0.707, 0.0]),
    "down_d": np.array([0.5, 0.5, 0.5, 0.5]),
}
CLOSES = {"pinch": PINCH, "fist": ALLEGRO_CLOSE}

SEED = {"joint1": 0.0, "joint2": 0.5, "joint3": 0.0, "joint4": -2.0,
        "joint5": 0.0, "joint6": 2.5, "joint7": 0.8}


def run_trial(orient, close_pose):
    m, d = make_model()
    amap = {}
    for i in range(m.nu):
        jid = int(m.actuator_trnid[i][0])
        jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if jn:
            amap[jn] = i
    nb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "needle")

    def set_ctrl(n, v):
        if n in amap:
            d.ctrl[amap[n]] = v

    def get_q(jn):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        return float(d.qpos[int(m.jnt_qposadr[jid])])

    for jn in PANDA_JOINTS + ALLEGRO_JOINTS:
        set_ctrl(jn, get_q(jn))
    for jn, v in ALLEGRO_OPEN.items():
        set_ctrl(jn, v)

    ik = ArmIK(m, d, "grasp_center", damping=0.05)

    # settle needle
    for _ in range(1500):
        mujoco.mj_step(m, d)
    needle = d.xpos[nb].copy()

    def drive(sol, hand, nsteps, settle):
        start = {jn: d.ctrl[amap[jn]] for jn in PANDA_JOINTS}
        hstart = {jn: d.ctrl[amap[jn]] for jn in ALLEGRO_JOINTS}
        for k in range(nsteps):
            a = (k + 1) / nsteps
            for jn in PANDA_JOINTS:
                set_ctrl(jn, start[jn] + (sol[jn] - start[jn]) * a)
            if hand is not None:
                for jn in ALLEGRO_JOINTS:
                    tv = hand.get(jn, hstart.get(jn, 0.0))
                    set_ctrl(jn, hstart[jn] + (tv - hstart[jn]) * a)
            mujoco.mj_step(m, d)
        for _ in range(settle):
            mujoco.mj_step(m, d)

    # approach
    sol = ik.solve_qpos(needle + [0, 0, 0.10], orient, seed=SEED, iters=400)
    drive(sol, ALLEGRO_OPEN, 800, 200)
    # descend
    live = d.xpos[nb].copy()
    sol = ik.solve_qpos(live + [0, 0, 0.0], orient,
                        seed={jn: get_q(jn) for jn in PANDA_JOINTS}, iters=400)
    drive(sol, ALLEGRO_OPEN, 700, 200)
    # close
    drive(sol, close_pose, 700, 300)
    grasp_z = d.xpos[nb][2]
    # lift
    sol = ik.solve_qpos(live + [0, 0, 0.18], orient,
                        seed={jn: get_q(jn) for jn in PANDA_JOINTS}, iters=400)
    drive(sol, close_pose, 1000, 200)
    lift = d.xpos[nb][2] - grasp_z
    return lift, ik.position_error(live + [0, 0, 0.18])


results = []
for oname, oq in ORIENTS.items():
    for cname, cp in CLOSES.items():
        try:
            lift, err = run_trial(oq, cp)
        except Exception as e:
            lift, err = -99, -1
            print(f"  {oname}/{cname} ERROR {e}")
        results.append((lift, oname, cname, err))
        print(f"{oname:8s} {cname:6s}  lift={lift*1000:7.1f}mm  reach_err={err*1000:5.1f}mm")

results.sort(reverse=True)
print("\n=== RANKED ===")
for lift, o, c, err in results:
    print(f"  {o:8s} {c:6s}  lift={lift*1000:7.1f}mm")

"""Map where the Panda+Allegro can reach a horizontal needle with a
TOP-DOWN grasp orientation (palm facing down, fingers wrapping the needle's
long axis).  We scan candidate needle (x,y) positions at the stand height and
report the full-pose IK reach error (position + orientation).  The best spot
is where we should place the needle stand.

Grasp orientation: grasp_center site frame should point its approach axis
straight down.  We sweep a few yaw angles too since the needle's long axis
matters for finger wrap.
"""
import numpy as np, mujoco
from src.env.robot import build_scene_model, PANDA_JOINTS
from src.control.ik import ArmIK

m = build_scene_model()
d = mujoco.MjData(m)
d.qpos[:] = m.key_qpos[0] if m.nkey else d.qpos
mujoco.mj_forward(m, d)
ik = ArmIK(m, d, "grasp_center", damping=0.04)

SEED = {"joint1": 0.0, "joint2": 0.55, "joint3": 0.0, "joint4": -1.9,
        "joint5": 0.0, "joint6": 2.4, "joint7": 0.8}

def quat_from_euler(r, p, y):
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.array([r, p, y]), "xyz")
    return q

# Candidate top-down orientations (palm down).  Base "down" then yaw sweep.
Z = 0.40
best = []
for x in [0.30, 0.35, 0.40, 0.45, 0.50]:
    for y in [-0.10, 0.0, 0.10]:
        for yaw in [0.0, np.pi/2, np.pi]:
            quat = quat_from_euler(np.pi, 0.0, yaw)  # flip palm to face down
            sol = ik.solve_qpos(np.array([x, y, Z]), quat, seed=SEED,
                                iters=400, rot_gain=0.4)
            # evaluate reach on a scratch state
            sc = mujoco.MjData(m)
            sc.qpos[:] = d.qpos
            for jn, v in sol.items():
                j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
                sc.qpos[int(m.jnt_qposadr[j])] = v
            mujoco.mj_forward(m, sc)
            sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "grasp_center")
            perr = np.linalg.norm(sc.site_xpos[sid] - [x, y, Z]) * 1000
            best.append((perr, x, y, yaw))

best.sort()
print("=== best top-down reach (pos err mm) ===")
for perr, x, y, yaw in best[:12]:
    print(f"  err={perr:6.1f}mm  pos=({x:.2f},{y:+.2f},{Z})  yaw={np.degrees(yaw):.0f}")

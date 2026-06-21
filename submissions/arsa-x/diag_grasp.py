"""Diagnostic: run the grasp skill and log grip metric, finger qpos, contacts."""
from __future__ import annotations
import numpy as np
import mujoco

from src.env.robot import build_scene_model, ARSALRobot, PANDA_JOINTS, ALLEGRO_JOINTS
from src.skills.grasp_needle import GraspNeedle


def grip_strength(model, data):
    s, n = 0.0, 0
    for jn in ALLEGRO_JOINTS:
        if jn.endswith(("j1", "j2", "j3")):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            if jid >= 0:
                s += float(data.qpos[int(model.jnt_qposadr[jid])])
                n += 1
    return min(1.0, s / max(n * 1.2, 1e-9)), s, n


def main():
    model = build_scene_model()
    data = mujoco.MjData(model)

    # set safe initial arm pose
    pose = {"joint1": 0.0, "joint2": -0.40, "joint3": 0.0, "joint4": -2.50,
            "joint5": -0.60, "joint6": 2.00, "joint7": 0.50}
    robot = ARSALRobot(model, data)
    robot.set_panda_pose(pose)
    mujoco.mj_forward(model, data)

    print("nu (actuators):", model.nu, " njnt:", model.njnt)
    # Confirm finger joints have actuators
    for jn in ["hand_ffj1", "hand_mfj1", "hand_rfj1", "hand_thj2"]:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        found = None
        for i in range(model.nu):
            if int(model.actuator_trnid[i][0]) == jid:
                found = i
                break
        rng = model.jnt_range[jid] if jid >= 0 else None
        print(f"  {jn}: jid={jid} actuator={found} range={rng}")

    skill = GraspNeedle(model, data)
    skill.initialize(duration=3.0)

    holder_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "needle_holder")

    dt = model.opt.timestep
    steps = int(4.0 / dt)
    for step in range(steps):
        res = skill.tick(dt)
        mujoco.mj_step(model, data)
        if step % 250 == 0 or step == steps - 1:
            g, gsum, gn = grip_strength(model, data)
            # finger qpos
            ff = data.qpos[int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hand_ffj2")])]
            th = data.qpos[int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hand_thj2")])]
            # holder contacts
            ncon_holder = 0
            for i in range(data.ncon):
                c = data.contact[i]
                b1 = int(model.geom_bodyid[c.geom1]); b2 = int(model.geom_bodyid[c.geom2])
                if holder_bid in (b1, b2):
                    ncon_holder += 1
            hpos = data.xpos[holder_bid]
            print(f"t={step*dt:4.2f} phase={skill._phase:8s} grip={g:.3f} (sum={gsum:.2f}/{gn}) "
                  f"ffj2={ff:.2f} thj2={th:.2f} holder_contacts={ncon_holder} holder_z={hpos[2]:.3f}")
        if res.status.name in ("SUCCESS", "FAILED"):
            print("RESULT:", res.status.name, res.message)
            break

    # distance between fingertip and holder at end
    holder_pos = data.xpos[holder_bid].copy()
    for bn in ["hand_ff_distal", "hand_th_distal", "hand_ff_proximal", "hand_th_proximal"]:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bn)
        if bid >= 0:
            d = np.linalg.norm(data.xpos[bid] - holder_pos)
            print(f"  dist {bn} -> holder = {d*1000:.1f} mm")


if __name__ == "__main__":
    main()

"""Physics read-outs shared by the games. Everything here is measured from MjData."""
from __future__ import annotations
import numpy as np
import mujoco


def bid(m, name):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)


def body_pos(m, d, name) -> np.ndarray:
    return d.xpos[bid(m, name)].copy()


def body_up(m, d, name) -> np.ndarray:
    """The body's local +z axis expressed in the world frame."""
    return d.xmat[bid(m, name)].reshape(3, 3)[:, 2].copy()


def tilt_deg(m, d, name) -> float:
    """Angle (deg) between the body's up-axis and world +z. 0 = upright, 90 = on its side."""
    up = body_up(m, d, name)
    c = float(np.clip(up[2], -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def lin_speed(m, d, name) -> float:
    v = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, bid(m, name), v, 0)
    return float(np.linalg.norm(v[3:]))


_FINGERS = ("left_finger", "right_finger")


def grasp_force(model, data, obj_body) -> float:
    """Total normal contact force (N) between the gripper fingers and a held body —
    read straight from the contact stream (`mj_contactForce`), the tactile signal the
    dexterous-hand entries use. Robust to which finger sub-geom touches."""
    fb = [bid(model, f) for f in _FINGERS]
    ob = bid(model, obj_body)
    f6 = np.zeros(6)
    total = 0.0
    for c in range(data.ncon):
        con = data.contact[c]
        pair = {model.geom_bodyid[con.geom1], model.geom_bodyid[con.geom2]}
        if ob in pair and (fb[0] in pair or fb[1] in pair):
            mujoco.mj_contactForce(model, data, c, f6)
            total += abs(float(f6[0]))
    return total


def touch(model, data) -> tuple:
    """Per-finger fingertip touch-sensor readings (N): (left, right)."""
    out = []
    for nm in ("touch_l", "touch_r"):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, nm)
        out.append(float(data.sensordata[model.sensor_adr[sid]]))
    return tuple(out)


def wrist_ft(model, data) -> tuple:
    """Wrist force-torque sensor: (|force| N, |torque| N·m) at the gripper mount."""
    out = []
    for nm in ("wrist_force", "wrist_torque"):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, nm)
        a = model.sensor_adr[sid]
        out.append(float(np.linalg.norm(data.sensordata[a:a + 3])))
    return tuple(out)


def settle(model, data, max_ticks=400, substeps=10, speed_tol=0.02):
    """Step until everything is (nearly) at rest, so props start from a stable state."""
    for _ in range(max_ticks):
        for _ in range(substeps):
            mujoco.mj_step(model, data)
        if float(np.abs(data.qvel).max()) < speed_tol:
            break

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


def settle(model, data, max_ticks=400, substeps=10, speed_tol=0.02):
    """Step until everything is (nearly) at rest, so props start from a stable state."""
    for _ in range(max_ticks):
        for _ in range(substeps):
            mujoco.mj_step(model, data)
        if float(np.abs(data.qvel).max()) < speed_tol:
            break

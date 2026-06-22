"""Measurement helpers — every reported quantity is a direct MuJoCo state read
(mj_contactForce on each arm's pad, beam hinge qpos), never a function of time."""
from __future__ import annotations
import numpy as np
import mujoco
from . import bench as B


def gid(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)


def beam_adr(model):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "beam_j")
    return model.jnt_qposadr[jid], model.jnt_dofadr[jid]


def beam_deg(model, data):
    qadr, _ = beam_adr(model)
    return float(np.degrees(data.qpos[qadr]))


# --- declared MJCF sensor readers (data.sensordata) ------------------------------------
def sensor_value(model, data, name):
    """Read a declared <sensor> by name from data.sensordata (float or vector)."""
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    if sid < 0:
        raise KeyError(f"no sensor named {name!r}")
    adr = model.sensor_adr[sid]
    dim = model.sensor_dim[sid]
    v = data.sensordata[adr:adr + dim]
    return float(v[0]) if dim == 1 else np.array(v)


def pad_touch(model, data, side):
    """One arm's declared `touch` sensor (N) — the tactile-pad measurement path, independent
    of the manual mj_contactForce read."""
    return sensor_value(model, data, f"{side}_touch")


def beam_encoder_deg(model, data):
    """Shared-beam angle (deg) from the declared `jointpos` encoder sensor (not raw qpos)."""
    return float(np.degrees(sensor_value(model, data, "beam_encoder_pos")))


def arm_force(model, data, info, side):
    """Contact-force magnitude (N) of one arm's pad on the shared beam."""
    pg = gid(model, info[side]["pad_g"])
    bg = gid(model, "beam_g")
    ff = np.zeros(6)
    tot = 0.0
    for i in range(data.ncon):
        c = data.contact[i]
        if pg in (c.geom1, c.geom2) and bg in (c.geom1, c.geom2):
            mujoco.mj_contactForce(model, data, i, ff)
            tot += float(np.linalg.norm(ff[:3]))
    return tot


def both_forces(model, data, info):
    return arm_force(model, data, info, "L"), arm_force(model, data, info, "R")

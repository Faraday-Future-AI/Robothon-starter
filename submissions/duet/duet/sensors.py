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

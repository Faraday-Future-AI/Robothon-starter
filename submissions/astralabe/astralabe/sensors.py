"""Measurement helpers. EVERY reported quantity comes from one of these — real MuJoCo
state (mj_contactForce, joint qpos), never a function of wall-clock time."""
from __future__ import annotations
import numpy as np
import mujoco
from . import hand as H


def gid(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)


def jadr(model, name):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    return model.jnt_qposadr[jid], model.jnt_dofadr[jid]


def fingertip_geoms(model):
    """Map finger name -> distal capsule geom id (the contact pad)."""
    out = {}
    for f in H.FINGERS + ["thumb"]:
        bname = f"{f}_dist" if f != "thumb" else "thumb_mid"
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        for g in range(model.ngeom):
            if model.geom_bodyid[g] == bid:
                out[f] = g
                break
    return out


def dial_angle(model, data, joint="dial_j"):
    """Dial angle in radians, straight from joint qpos (no time dependence)."""
    qadr = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint)]
    return float(data.qpos[qadr])


def contact_force_on(model, data, geom_id):
    """Total contact-force magnitude (N) on a geom, summed over its active contacts."""
    ff = np.zeros(6)
    tot = 0.0
    for i in range(data.ncon):
        c = data.contact[i]
        if geom_id in (c.geom1, c.geom2):
            mujoco.mj_contactForce(model, data, i, ff)
            tot += float(np.linalg.norm(ff[:3]))
    return tot


def per_finger_force(model, data, target_gid, tip_gids):
    """Per-finger contact-force magnitude (N) against a target geom."""
    ff = np.zeros(6)
    per = {f: 0.0 for f in tip_gids}
    for i in range(data.ncon):
        c = data.contact[i]
        if target_gid not in (c.geom1, c.geom2):
            continue
        for f, g in tip_gids.items():
            if g in (c.geom1, c.geom2):
                mujoco.mj_contactForce(model, data, i, ff)
                per[f] += float(np.linalg.norm(ff[:3]))
    return per

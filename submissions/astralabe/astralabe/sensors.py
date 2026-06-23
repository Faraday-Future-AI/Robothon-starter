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


# --- declared MJCF sensor readers (data.sensordata) ------------------------------------
def sensor_value(model, data, name):
    """Read a declared <sensor> by name from data.sensordata (returns a float or vector)."""
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    if sid < 0:
        raise KeyError(f"no sensor named {name!r}")
    adr = model.sensor_adr[sid]
    dim = model.sensor_dim[sid]
    v = data.sensordata[adr:adr + dim]
    return float(v[0]) if dim == 1 else np.array(v)


def touch_total(model, data, fingers=None):
    """Sum of the declared fingertip TOUCH sensors (N) — the tactile-pad measurement path,
    independent of the manual mj_contactForce read used by control."""
    fingers = fingers or (H.FINGERS + ["thumb"])
    tot = 0.0
    for f in fingers:
        try:
            tot += sensor_value(model, data, f"{f}_touch")
        except KeyError:
            pass
    return tot


def dial_encoder_deg(model, data):
    """Dial angle (deg) from the declared rotary-encoder JOINTPOS sensor (not raw qpos)."""
    return float(np.degrees(sensor_value(model, data, "dial_encoder_pos")))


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


# --- free-object grasp helpers (contact analysis between the hand and a grasped part) ---
def hand_geom_ids(model):
    """Geom ids belonging to the hand (contype bit 1 after bench._assign_groups)."""
    return {g for g in range(model.ngeom) if model.geom_contype[g] == 1}


def part_geom_ids(model, prefix="obj_"):
    """Geom ids of the free graspable part (stem + optional cap)."""
    out = set()
    for g in range(model.ngeom):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if nm.startswith(prefix):
            out.add(g)
    return out


def grip_force_on_part(model, data, part_gids, hand_gids):
    """Total contact-force magnitude (N) the HAND applies to the part — summed over every
    hand<->part contact (stem and cap). This is the honest 'grip force': a direct mj_* read."""
    ff = np.zeros(6)
    tot = 0.0
    for i in range(data.ncon):
        c = data.contact[i]
        a, b = c.geom1, c.geom2
        if (a in part_gids and b in hand_gids) or (b in part_gids and a in hand_gids):
            mujoco.mj_contactForce(model, data, i, ff)
            tot += float(np.linalg.norm(ff[:3]))
    return tot


def friction_cone_margins(model, data, part_gids, hand_gids):
    """Per hand<->part contact, the Coulomb friction-cone margin mu*fn - |ft| (N), from the
    contact-frame force (ff[0]=normal, ff[1:3]=tangential) and the contact's own mu. A negative
    margin = that contact is at/over the slip boundary. Returns (margins, min_margin, n_contacts)."""
    ff = np.zeros(6)
    margins = []
    for i in range(data.ncon):
        c = data.contact[i]
        a, b = c.geom1, c.geom2
        if not ((a in part_gids and b in hand_gids) or (b in part_gids and a in hand_gids)):
            continue
        mujoco.mj_contactForce(model, data, i, ff)
        fn = abs(float(ff[0]))
        ft = float(np.hypot(ff[1], ff[2]))
        mu = float(c.friction[0])
        margins.append(mu * fn - ft)
    if not margins:
        return [], 0.0, 0
    return margins, float(min(margins)), len(margins)

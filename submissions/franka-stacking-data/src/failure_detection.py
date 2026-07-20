"""
Measurable-state primitives for the failure taxonomy (Sec 3.5). Every
check here reads actual simulation state (contacts, positions,
orientations, velocities) -- nothing here is a visual/heuristic guess.
"""
import numpy as np
import mujoco

from config import SETTLING_STEPS, SIM_TIMESTEP

STABILITY_POS_TOL = 0.010   # meters -- block center allowed to drift this much and still count "stable"
STABILITY_ROT_TOL = 0.15    # radians (~8.6 deg) allowed rotation and still count "stable"
IMMEDIATE_WINDOW_STEPS = 100  # short post-retract check, before the full settling window


def current_step(model, data):
    """Absolute step index since the episode's reset_scene call (data.time
    is reset to 0 by mj_resetData/mj_resetDataKeyframe and accumulates by
    model.opt.timestep every mj_step, so this needs no manual counter)."""
    return int(round(data.time / model.opt.timestep))


def block_geom_id(model, block_name):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, block_name)
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == bid:
            return g
    raise ValueError(f"no geom found for body {block_name}")


def get_finger_geom_ids(model):
    ids = []
    for bname in ("left_finger", "right_finger"):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        for g in range(model.ngeom):
            if model.geom_bodyid[g] == bid:
                ids.append(g)
    return ids


def is_gripper_contacting_block(model, data, block_name, finger_geom_ids=None):
    """True if either finger geom currently has an active contact with the
    named block's geom."""
    if finger_geom_ids is None:
        finger_geom_ids = get_finger_geom_ids(model)
    bgeom = block_geom_id(model, block_name)
    for i in range(data.ncon):
        c = data.contact[i]
        if (c.geom1 == bgeom and c.geom2 in finger_geom_ids) or \
           (c.geom2 == bgeom and c.geom1 in finger_geom_ids):
            return True
    return False


def contact_lost(model, data, block_name, finger_geom_ids, ctrl_hold, debounce_checks=40,
                  height_drop_thresh=0.01, logger=None):
    """Cheap single-instant contact check first; only if THAT shows no
    contact do we spend extra steps (holding ctrl_hold fixed) confirming
    the block is actually falling -- not just that contact briefly wasn't
    registered. Requiring only 'no contact right now' turned out to
    false-positive on momentary contact-solver blips that don't
    correspond to the block actually dropping (checking every waypoint
    with contact-absence alone flagged failures on cases that, left
    alone, would have completed fine); requiring the block's height to
    have also genuinely fallen during the debounce window is a more
    physically direct signal of a real drop."""
    if is_gripper_contacting_block(model, data, block_name, finger_geom_ids):
        return False
    block_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, block_name)
    z0 = data.xpos[block_id][2]
    for _ in range(debounce_checks):
        data.ctrl[:] = ctrl_hold
        mujoco.mj_step(model, data)
        if logger is not None:
            logger.log_step(model, data)
        if is_gripper_contacting_block(model, data, block_name, finger_geom_ids):
            return False
    z1 = data.xpos[block_id][2]
    return (z0 - z1) > height_drop_thresh


def get_block_pose(model, data, block_name):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, block_name)
    return data.xpos[bid].copy(), data.xquat[bid].copy()


def pose_delta(pos_a, quat_a, pos_b, quat_b):
    """(position_delta_norm, rotation_delta_norm_radians) between two poses."""
    pos_delta = np.linalg.norm(np.asarray(pos_b) - np.asarray(pos_a))
    neg_a = np.zeros(4)
    mujoco.mju_negQuat(neg_a, np.asarray(quat_a))
    rel = np.zeros(4)
    mujoco.mju_mulQuat(rel, np.asarray(quat_b), neg_a)
    rot_vec = np.zeros(3)
    mujoco.mju_quat2Vel(rot_vec, rel, 1.0)
    return pos_delta, np.linalg.norm(rot_vec)


def is_stable(model, data, block_names, ref_poses, pos_tol=STABILITY_POS_TOL,
              rot_tol=STABILITY_ROT_TOL):
    """Check every block in block_names against its reference pose
    (captured earlier, e.g. right after placement). Returns (all_stable,
    per_block_deltas)."""
    all_stable = True
    deltas = {}
    for bname in block_names:
        pos, quat = get_block_pose(model, data, bname)
        ref_pos, ref_quat = ref_poses[bname]
        pd, rd = pose_delta(ref_pos, ref_quat, pos, quat)
        deltas[bname] = (pd, rd)
        if pd > pos_tol or rd > rot_tol:
            all_stable = False
    return all_stable, deltas

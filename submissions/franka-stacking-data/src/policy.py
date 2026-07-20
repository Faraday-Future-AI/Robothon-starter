"""
Scripted waypoint pick-and-place policy for a single block.

Uses the fixed 'home' orientation as the constant top-down grasp
orientation throughout (confirmed: its local +Z axis points straight down
in world frame), and the empirically-measured HAND_TO_GRASP_Z_OFFSET to
know how far to descend for the fingertip pads to reach a block's height.
"""
import numpy as np
import mujoco

from ik import solve_ik
from config import GRIPPER_CTRL_OPEN, GRIPPER_CTRL_CLOSED, HAND_TO_GRASP_Z_OFFSET
from failure_detection import (get_finger_geom_ids, contact_lost,
                                current_step)

APPROACH_CLEARANCE = 0.10  # meters above grasp height for approach/transport/retract


MIN_SETTLE_STEPS = 400
STEPS_PER_METER = 8000       # calibrated against the lift distance (0.10m/800steps) that was
                              # already known to hold a grasp reliably
TARGET_WAYPOINT_DISTANCE = 0.0025  # matches lift's per-waypoint spacing (0.10m / 40 waypoints)
MIN_WAYPOINTS = 40


def move_to(model, data, target_pos, target_quat, gripper_ctrl, settle_steps=None,
            n_waypoints=None, on_waypoint=None, logger=None):
    """Move smoothly from the current hand position to target_pos/quat by
    interpolating through n_waypoints sub-targets (solving IK at each),
    also ramping gripper ctrl smoothly from its current value to
    gripper_ctrl over the same waypoints (an abrupt open/close was found,
    empirically, to impart a small lateral kick to a held block). If
    settle_steps/n_waypoints are None, both scale with the actual distance
    to travel -- a fixed budget for either was found (empirically) to
    make long moves like transport effectively less gentle than short
    ones like lift (bigger per-transition jumps and/or higher implied
    speed), which could shake a held block loose partway through a long
    move even though the same budget was fine for a short one.

    on_waypoint(model, data), if given, is called after every waypoint's
    steps; if it returns True, the move aborts immediately (used to stop
    early once a dropped/failed grasp is detected, rather than continuing
    to 'transport' empty air toward a target). logger, if given, gets a
    log_step(model, data) call after every physics step."""
    hand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")
    start_pos = data.xpos[hand_id].copy()
    start_grip = data.ctrl[7]
    dist = np.linalg.norm(np.asarray(target_pos) - start_pos)

    if settle_steps is None:
        settle_steps = max(MIN_SETTLE_STEPS, int(dist * STEPS_PER_METER))
    if n_waypoints is None:
        n_waypoints = max(MIN_WAYPOINTS, int(dist / TARGET_WAYPOINT_DISTANCE))

    steps_per_wp = max(1, settle_steps // n_waypoints)

    pos_err = rot_err = None
    for wp in range(1, n_waypoints + 1):
        alpha = wp / n_waypoints
        wp_target = start_pos + alpha * (np.asarray(target_pos) - start_pos)
        wp_grip = start_grip + alpha * (gripper_ctrl - start_grip)
        joint_angles, pos_err, rot_err = solve_ik(model, data, wp_target, target_quat)
        for _ in range(steps_per_wp):
            data.ctrl[0:7] = joint_angles
            data.ctrl[7] = wp_grip
            mujoco.mj_step(model, data)
            if logger is not None:
                logger.log_step(model, data)
        if on_waypoint is not None and on_waypoint(model, data):
            break
    return pos_err, rot_err


def settle_until_still(model, data, hold_pos, hold_quat, gripper_ctrl,
                       block_body_name, vel_thresh=0.005, max_steps=600, check_every=20,
                       logger=None):
    """Hold position/gripper fixed and step until the named block's linear
    velocity drops below vel_thresh (or max_steps is hit). Used right
    before opening the gripper -- releasing while the block still has
    residual velocity from the descend was suspected of causing the
    placement 'kick' seen in earlier single-block testing."""
    joint_angles, _, _ = solve_ik(model, data, hold_pos, hold_quat)
    block_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, block_body_name)
    dof_adr = model.jnt_dofadr[model.body_jntadr[block_id]]
    steps_taken = 0
    while steps_taken < max_steps:
        for _ in range(check_every):
            data.ctrl[0:7] = joint_angles
            data.ctrl[7] = gripper_ctrl
            mujoco.mj_step(model, data)
            if logger is not None:
                logger.log_step(model, data)
        steps_taken += check_every
        lin_vel = np.linalg.norm(data.qvel[dof_adr:dof_adr + 3])
        if lin_vel < vel_thresh:
            break
    return steps_taken


MISPLACEMENT_POS_TOL = 0.045  # meters, final block center vs intended target -- roughly one
                                # full block width, calibrated against this system's established
                                # settling-noise floor (a few mm to several cm even in good cases)
LIFTED_HEIGHT_MARGIN = 0.03   # meters above pickup height counting as "actually lifted"


def pick_and_place(model, data, block_body_name, place_xy, hand_quat,
                    place_z=None, settle_steps=None, verbose=True, logger=None):
    """
    Scripted pick-and-place of one block onto a new table location, with
    contact-based failure detection woven through the carrying phase.

    place_xy: (x, y) target for the block's new position.
    place_z: target height for the block's CENTER once placed. If None,
    defaults to the block's current height (i.e. same-height lateral move
    on the table). For stacking, pass the intended stack height instead.

    Returns a dict:
      outcome: None (no failure detected here -- caller still needs to
               check post-settling stability separately) or one of
               'grasp_failure' / 'drop_in_transit' / 'misplacement'
      failure_timestep: int or None
      final_pos: np.array, wherever the block actually ended up
      intended_pos: np.array, where it was supposed to end up
    """
    block_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, block_body_name)
    block_pos0 = data.xpos[block_id].copy()
    grasp_z = block_pos0[2] + HAND_TO_GRASP_Z_OFFSET
    approach_z = grasp_z + APPROACH_CLEARANCE

    if place_z is None:
        place_z = block_pos0[2]
    place_grasp_z = place_z + HAND_TO_GRASP_Z_OFFSET
    place_approach_z = max(approach_z, place_grasp_z + APPROACH_CLEARANCE)
    intended_pos = np.array([place_xy[0], place_xy[1], place_z])

    def do_stage(name, xy, z, grip, on_waypoint=None):
        target = np.array([xy[0], xy[1], z])
        pos_err, rot_err = move_to(model, data, target, hand_quat, grip, settle_steps,
                                    on_waypoint=on_waypoint, logger=logger)
        if verbose:
            print(f"  [{name}] target=({xy[0]:.3f},{xy[1]:.3f},{z:.3f}) "
                  f"ik_pos_err={pos_err:.4f} ik_rot_err={rot_err:.4f} "
                  f"block_pos={data.xpos[block_id]}")

    do_stage("approach",         block_pos0[:2], approach_z, GRIPPER_CTRL_OPEN)
    do_stage("descend_to_grasp", block_pos0[:2], grasp_z,    GRIPPER_CTRL_OPEN)
    do_stage("close_gripper",    block_pos0[:2], grasp_z,    GRIPPER_CTRL_CLOSED)

    settle_until_still(model, data, np.array([*block_pos0[:2], grasp_z]),
                        hand_quat, GRIPPER_CTRL_CLOSED, block_body_name, logger=logger)

    finger_ids = get_finger_geom_ids(model)
    hold_ctrl = data.ctrl.copy()
    if contact_lost(model, data, block_body_name, finger_ids, hold_ctrl, logger=logger):
        ts = current_step(model, data)
        if verbose:
            print(f"  [grasp_failure] detected at step {ts}: no gripper-block contact after close+settle")
        return dict(outcome="grasp_failure", failure_timestep=ts,
                    final_pos=data.xpos[block_id].copy(), intended_pos=intended_pos)

    # Track the max height reached during the carry, without aborting on
    # momentary dips -- a mid-flight abort-on-first-blip approach turned
    # out to flag transient contact-solver blips that would have resolved
    # fine if the motion had been allowed to continue (confirmed: the
    # detected failure step was consistent across multiple debounce
    # settings, meaning it's a real but apparently recoverable event, not
    # measurement noise). Checking the actual landed position after the
    # move completes is a more robust signal of a genuine, lasting drop.
    max_height = dict(z=block_pos0[2])

    def track_height(model, data):
        max_height["z"] = max(max_height["z"], data.xpos[block_id][2])
        return False  # never abort early

    do_stage("lift_and_transport", place_xy, place_approach_z, GRIPPER_CTRL_CLOSED,
              on_waypoint=track_height)

    ever_lifted = max_height["z"] > block_pos0[2] + LIFTED_HEIGHT_MARGIN
    cur_pos = data.xpos[block_id].copy()
    still_elevated = cur_pos[2] > block_pos0[2] + LIFTED_HEIGHT_MARGIN

    if not still_elevated:
        ts = current_step(model, data)
        outcome = "grasp_failure" if not ever_lifted else "drop_in_transit"
        if verbose:
            print(f"  [{outcome}] detected at step {ts}: after lift_and_transport, block at "
                  f"{cur_pos} (back near pickup height {block_pos0[2]:.4f} -- not still being carried)")
        return dict(outcome=outcome, failure_timestep=ts,
                    final_pos=cur_pos, intended_pos=intended_pos)

    do_stage("descend_to_place", place_xy, place_grasp_z, GRIPPER_CTRL_CLOSED,
              on_waypoint=track_height)

    settle_until_still(model, data, np.array([place_xy[0], place_xy[1], place_grasp_z]),
                        hand_quat, GRIPPER_CTRL_CLOSED, block_body_name, logger=logger)

    do_stage("open_gripper", place_xy, place_grasp_z, GRIPPER_CTRL_OPEN)

    settle_until_still(model, data, np.array([place_xy[0], place_xy[1], place_grasp_z]),
                        hand_quat, GRIPPER_CTRL_OPEN, block_body_name, logger=logger)
    settled_pos = data.xpos[block_id].copy()
    if verbose:
        print(f"  [settled after release] block_pos={settled_pos}")

    do_stage("retract", place_xy, place_approach_z, GRIPPER_CTRL_OPEN)

    pos_err = np.linalg.norm(settled_pos - intended_pos)
    if pos_err > MISPLACEMENT_POS_TOL:
        ts = current_step(model, data)
        if verbose:
            print(f"  [misplacement] detected at step {ts}: final pos {settled_pos} vs "
                  f"intended {intended_pos}, error={pos_err:.4f}")
        return dict(outcome="misplacement", failure_timestep=ts,
                    final_pos=settled_pos, intended_pos=intended_pos)

    return dict(outcome=None, failure_timestep=None, final_pos=settled_pos, intended_pos=intended_pos)


def stack_blocks(model, data, block_names, stack_xy, hand_quat, verbose=True, logger=None):
    """
    Pick up each block in block_names (in order) and stack it at stack_xy,
    each layer's height derived from the ACTUAL half-size of that block
    (randomization means blocks are no longer all the same size). The 2nd
    and later blocks are targeted at the PREVIOUS block's actual observed
    (settled) xy position rather than the nominal stack_xy, since
    placement isn't perfectly precise -- this keeps each new block
    landing on top of where the last one really is, rather than
    compounding misalignment.

    Stops at the first block whose pick_and_place reports a failure
    (grasp_failure / drop_in_transit / misplacement) -- no point stacking
    further blocks on top of one that was never placed correctly.

    Returns dict(placed=[(block_name, settled_pos), ...], outcome=None or
    the failure label, failure_timestep=None or int).
    """
    def half_size(bname):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        for g in range(model.ngeom):
            if model.geom_bodyid[g] == bid:
                return model.geom_size[g][2]
        raise ValueError(f"no geom found for body {bname}")

    placed = []
    current_xy = np.array(stack_xy, dtype=float)
    stack_top_z = None  # z of the top surface of whatever's been stacked so far

    for i, bname in enumerate(block_names):
        hs = half_size(bname)
        if stack_top_z is None:
            block_id0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            place_z = data.xpos[block_id0][2]  # this block's own natural resting height
        else:
            place_z = stack_top_z + hs
        if verbose:
            print(f"--- stacking {bname} (layer {i}, half_size={hs:.4f}) "
                  f"at xy={current_xy}, place_z={place_z:.4f} ---")
        result = pick_and_place(model, data, bname, current_xy, hand_quat,
                                 place_z=place_z, verbose=verbose, logger=logger)
        if result["outcome"] is not None:
            return dict(placed=placed, outcome=result["outcome"],
                        failure_timestep=result["failure_timestep"])
        settled_pos = result["final_pos"]
        placed.append((bname, settled_pos))
        current_xy = settled_pos[:2]
        stack_top_z = settled_pos[2] + hs  # top of the block we just placed

    return dict(placed=placed, outcome=None, failure_timestep=None)

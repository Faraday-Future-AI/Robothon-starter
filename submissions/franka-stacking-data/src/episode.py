"""
Full episode runner (Sec 3.5): randomize -> attempt the 3-block stack
(with grasp_failure / drop_in_transit / misplacement detection woven
through pick_and_place) -> if all 3 land, continuously monitor stability
through the settling window to classify immediate_collapse /
delayed_collapse / success, with a precise failure_timestep.
"""
import numpy as np
import mujoco

from config import SETTLING_STEPS
from randomize import sample_episode_params, apply_episode_params, BLOCK_NAMES
from model_loading import reset_scene
from policy import stack_blocks
from failure_detection import (get_block_pose, is_stable, current_step,
                                IMMEDIATE_WINDOW_STEPS)
from logging_schema import EpisodeLogger


def monitor_settling(model, data, block_names, check_every=5, logger=None):
    """Step through the full settling window, checking stability against
    the poses captured at the start of this call, every check_every
    steps (fine enough for a precise failure_timestep without checking
    literally every single step). Returns (outcome, failure_timestep)
    where outcome is 'success', 'immediate_collapse', or
    'delayed_collapse'."""
    ref_poses = {bname: get_block_pose(model, data, bname) for bname in block_names}
    ctrl0 = data.ctrl.copy()
    start_step = current_step(model, data)

    steps_done = 0
    while steps_done < SETTLING_STEPS:
        n = min(check_every, SETTLING_STEPS - steps_done)
        for _ in range(n):
            data.ctrl[:] = ctrl0
            mujoco.mj_step(model, data)
            if logger is not None:
                logger.log_step(model, data)
        steps_done += n

        stable, _ = is_stable(model, data, block_names, ref_poses)
        if not stable:
            elapsed = current_step(model, data) - start_step
            outcome = "immediate_collapse" if elapsed <= IMMEDIATE_WINDOW_STEPS else "delayed_collapse"
            return outcome, current_step(model, data)

    return "success", None


def run_episode(model, data, episode_id, hand_quat, stack_xy, rng, table_top_z,
                 verbose=False, log_dir=None):
    """Run one full randomized episode. Returns a dict matching the
    episode-level schema from Sec 3.6. If log_dir is given, also writes
    the per-timestep .npz + episode .json there."""
    params = sample_episode_params(rng, table_top_z)
    apply_episode_params(model, data, params)
    reset_scene(model, data, block_positions={
        bname: params["block_positions_initial"][i] for i, bname in enumerate(BLOCK_NAMES)
    })

    logger = EpisodeLogger(model) if log_dir is not None else None

    stack_result = stack_blocks(model, data, list(BLOCK_NAMES), stack_xy, hand_quat,
                                 verbose=verbose, logger=logger)

    if stack_result["outcome"] is not None:
        outcome_label = stack_result["outcome"]
        failure_timestep = stack_result["failure_timestep"]
    else:
        outcome_label, failure_timestep = monitor_settling(model, data, list(BLOCK_NAMES),
                                                             logger=logger)

    record = {
        "episode_id": episode_id,
        "outcome_label": outcome_label,
        "failure_timestep": failure_timestep,
        "randomization_params": {
            "block_sizes": [round(2 * hs, 5) for hs in params["block_half_sizes"]],  # full edge length
            "block_positions_initial": [list(np.round(p, 5)) for p in params["block_positions_initial"]],
            "block_colors": [list(np.round(c, 4)) for c in params["block_colors"]],
            "friction_preset": params["friction_preset"],
        },
    }

    if log_dir is not None:
        logger.save(log_dir, record)

    return record

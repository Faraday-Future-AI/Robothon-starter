"""
Per-episode randomization (Sec 3.4): block position, size, color, and a
2-way friction preset (normal / low). Applied by mutating the already-
loaded model/data in place -- MuJoCo allows changing geom_size, geom_rgba,
and geom_friction on a compiled model at runtime; only structural changes
(adding/removing bodies) would require recompiling from XML, and we don't
need those here since every episode always has exactly 3 blocks.
"""
import numpy as np

from config import NUM_BLOCKS, FRICTION_PRESETS

BLOCK_NAMES = ("block1", "block2", "block3")

# --- Randomization ranges ---
SIZE_HALF_RANGE = (0.018, 0.025)     # per-axis half-size (cube), meters -- lower bound raised from
                                      # 0.015 after finding smaller blocks made landing on a
                                      # partially-built stack's small top surface unreliable given
                                      # our placement precision (a real landing-precision limit, not
                                      # a bug -- see debugging notes -- but one we don't want
                                      # dominating episode outcomes over the taxonomy Phase 4 wants)
SPAWN_X_RANGE = (0.35, 0.60)
SPAWN_Y_RANGE = (-0.22, 0.22)
MIN_SEPARATION_MARGIN = 0.015        # extra clearance beyond touching half-sizes

FRICTION_VALUES = {
    "normal": (1.5, 0.005, 0.0001),   # bumped from 1.0 -- combined with the gripper stiffness
                                        # boost in model_loading.py, gives a robust grip margin
                                        # across the full randomized size range (see debugging notes)
    "low":    (0.20, 0.002, 0.0001),   # starting point -- to be tuned in Phase 4 against
                                        # actual delayed_collapse behavior during settling
}


def sample_block_positions(rng, half_sizes, z_center_fn, max_tries=200):
    """Sample non-overlapping (x, y) for each block, given each block's own
    half-size (so separation scales with actual randomized size, not a
    fixed constant). z is derived per-block via z_center_fn(half_size)."""
    positions = []
    for i in range(NUM_BLOCKS):
        for _ in range(max_tries):
            x = rng.uniform(*SPAWN_X_RANGE)
            y = rng.uniform(*SPAWN_Y_RANGE)
            ok = True
            for j, (px, py) in enumerate(positions):
                min_dist = half_sizes[i] + half_sizes[j] + MIN_SEPARATION_MARGIN
                if np.hypot(x - px, y - py) < min_dist:
                    ok = False
                    break
            if ok:
                positions.append((x, y))
                break
        else:
            raise RuntimeError("could not find non-overlapping block positions "
                                "-- spawn region may be too small for these sizes")
    return [(x, y, z_center_fn(half_sizes[i])) for i, (x, y) in enumerate(positions)]


def sample_episode_params(rng, table_top_z):
    """Sample all 4 randomized factors for one episode."""
    half_sizes = [rng.uniform(*SIZE_HALF_RANGE) for _ in range(NUM_BLOCKS)]
    positions = sample_block_positions(
        rng, half_sizes, z_center_fn=lambda hs: table_top_z + hs)
    colors = [tuple(rng.uniform(0, 1, size=3)) + (1.0,) for _ in range(NUM_BLOCKS)]
    friction_preset = rng.choice(FRICTION_PRESETS)
    return {
        "block_half_sizes": half_sizes,
        "block_positions_initial": positions,
        "block_colors": colors,
        "friction_preset": friction_preset,
    }


def apply_episode_params(model, data, params):
    """Mutate the loaded model/data to reflect sampled params. Call
    mj_forward afterward (or let the next reset_scene/mj_step do it)."""
    import mujoco
    friction_vals = FRICTION_VALUES[params["friction_preset"]]

    for i, bname in enumerate(BLOCK_NAMES):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        hs = params["block_half_sizes"][i]

        # geom is the sole geom on this body -- find it directly
        for g in range(model.ngeom):
            if model.geom_bodyid[g] == bid:
                model.geom_size[g] = [hs, hs, hs]
                model.geom_rgba[g] = params["block_colors"][i]
                model.geom_friction[g] = friction_vals
                break

        # update the body's declared default position too, so reset_scene's
        # "use model.body_pos when no override given" fallback stays correct
        model.body_pos[bid] = params["block_positions_initial"][i]

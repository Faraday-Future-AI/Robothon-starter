"""
Render a single randomized episode to demo.mp4.

This mirrors episode.run_episode's internal logic exactly (randomize ->
apply -> reset_scene -> stack_blocks -> monitor_settling if all 3 land)
but passes in a frame-grabbing logger instead of an EpisodeLogger, since
run_episode() only builds an EpisodeLogger internally when log_dir is
given and doesn't accept an external logger. Keeping the two in sync: if
episode.py's run_episode logic changes, mirror the change here too.

Usage (from submissions/franka-stacking-data/src/):
    python render_demo.py --out ../demo.mp4 --seed 0

If --seed 0 doesn't land on an interesting outcome, try a few other seeds
-- delayed_collapse is ~3-4% of episodes per the real batch data, so a
handful of seeds should find one; grasp_failure/immediate_collapse are
rarer (~1-3%) and may take more tries. Pass --episodes N to stitch
several seeds into one longer video.
"""
import argparse
import os

import numpy as np
import mujoco
import imageio

from model_loading import load_model, reset_scene
from randomize import sample_episode_params, apply_episode_params, BLOCK_NAMES
from policy import stack_blocks
from failure_detection import get_block_pose, is_stable, current_step, IMMEDIATE_WINDOW_STEPS
from config import SETTLING_STEPS

SCENE_PATH = "../scenes/stacking_scene.xml"  # matches run_batch.py exactly
TABLE_TOP_Z = 0.4                             # matches run_batch.py exactly

RENDER_WIDTH = 640
RENDER_HEIGHT = 480
FPS = 30
SIM_TIMESTEP = 0.002  # from config.py
STEPS_PER_FRAME = max(1, round((1 / SIM_TIMESTEP) / FPS))


class FrameGrabbingLogger:
    """Same .log_step(model, data) interface EpisodeLogger provides (per
    its use inside policy.py / episode.py), but grabs a rendered frame
    every STEPS_PER_FRAME physics steps instead of recording arrays."""

    def __init__(self, renderer, frames, camera=None):
        self.renderer = renderer
        self.frames = frames
        self.camera = camera
        self._step_count = 0

    def log_step(self, model, data):
        self._step_count += 1
        if self._step_count % STEPS_PER_FRAME == 0:
            self._grab(model, data)

    def grab_now(self, model, data):
        self._grab(model, data)

    def _grab(self, model, data):
        if self.camera is not None:
            self.renderer.update_scene(data, camera=self.camera)
        else:
            self.renderer.update_scene(data)
        self.frames.append(self.renderer.render().copy())


def monitor_settling_with_video(model, data, block_names, logger, check_every=5):
    """Exact mirror of episode.monitor_settling, with our frame-grabbing
    logger threaded through instead of an EpisodeLogger."""
    ref_poses = {bname: get_block_pose(model, data, bname) for bname in block_names}
    ctrl0 = data.ctrl.copy()
    start_step = current_step(model, data)

    steps_done = 0
    while steps_done < SETTLING_STEPS:
        n = min(check_every, SETTLING_STEPS - steps_done)
        for _ in range(n):
            data.ctrl[:] = ctrl0
            mujoco.mj_step(model, data)
            logger.log_step(model, data)
        steps_done += n

        stable, _ = is_stable(model, data, block_names, ref_poses)
        if not stable:
            elapsed = current_step(model, data) - start_step
            outcome = "immediate_collapse" if elapsed <= IMMEDIATE_WINDOW_STEPS else "delayed_collapse"
            return outcome, current_step(model, data)

    return "success", None


def run_one_video_episode(model, data, hand_id, stack_xy, rng, logger, verbose=True):
    params = sample_episode_params(rng, TABLE_TOP_Z)
    apply_episode_params(model, data, params)
    reset_scene(model, data, block_positions={
        bname: params["block_positions_initial"][i] for i, bname in enumerate(BLOCK_NAMES)
    })
    logger.grab_now(model, data)  # capture the initial pose before any motion

    hand_quat = data.xquat[hand_id].copy()
    stack_result = stack_blocks(model, data, list(BLOCK_NAMES), stack_xy, hand_quat,
                                 verbose=verbose, logger=logger)

    if stack_result["outcome"] is not None:
        outcome = stack_result["outcome"]
    else:
        outcome, _ = monitor_settling_with_video(model, data, list(BLOCK_NAMES), logger)

    return params, outcome


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../demo.mp4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=1,
                     help="stitch this many consecutive seeds into one video")
    ap.add_argument("--stack-x", type=float, default=0.6)
    ap.add_argument("--stack-y", type=float, default=0.0)
    ap.add_argument("--camera", type=str, default=None,
                     help="named <camera> from the scene XML, if any; "
                          "default uses MuJoCo's built-in free camera")
    args = ap.parse_args()

    scene_path = os.path.abspath(SCENE_PATH)
    print(f"Loading model from: {scene_path}")
    model, data = load_model(SCENE_PATH)
    hand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")

    renderer = mujoco.Renderer(model, height=RENDER_HEIGHT, width=RENDER_WIDTH)
    frames = []
    logger = FrameGrabbingLogger(renderer, frames, camera=args.camera)

    for i in range(args.episodes):
        seed = args.seed + i
        print(f"=== episode seed={seed} ===")
        rng = np.random.default_rng(seed)
        params, outcome = run_one_video_episode(
            model, data, hand_id, (args.stack_x, args.stack_y), rng, logger)
        print(f"  friction={params['friction_preset']}  outcome={outcome}")

    out_path = os.path.abspath(args.out)
    print(f"Writing {len(frames)} frames -> {out_path} @ {FPS}fps")
    imageio.mimwrite(out_path, frames, fps=FPS, quality=8)
    print("Done.")


if __name__ == "__main__":
    main()

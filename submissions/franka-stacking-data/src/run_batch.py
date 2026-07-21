"""
Batch episode runner for validation (Build Order step 8). Runs a range of
seeds and appends episode-level records (NOT full per-timestep logs --
those are verified separately and are too large to write for hundreds of
episodes) to a JSONL file, one line per episode, so it can be invoked in
smaller chunks across multiple calls without losing progress.

Usage: python run_batch.py --start 0 --count 50 --out ../data/batch_results.jsonl
"""
import argparse
import json
import time

import numpy as np
import mujoco

from model_loading import load_model, reset_scene
from episode import run_episode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--out", type=str, default="../data/batch_results.jsonl")
    p.add_argument("--stack-x", type=float, default=0.6)
    p.add_argument("--stack-y", type=float, default=0.0)
    args = p.parse_args()

    model, data = load_model("../scenes/stacking_scene.xml")
    hand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")

    t0 = time.time()
    with open(args.out, "a") as f:
        for i in range(args.count):
            seed = args.start + i
            rng = np.random.default_rng(seed)
            reset_scene(model, data)
            home_quat = data.xquat[hand_id].copy()
            record = run_episode(model, data, f"ep_{seed:05d}", home_quat,
                                  (args.stack_x, args.stack_y), rng, table_top_z=0.4,
                                  verbose=False, log_dir=None)
            f.write(json.dumps(record, default=lambda o: o.item() if hasattr(o, "item") else o) + "\n")
            f.flush()

    elapsed = time.time() - t0
    print(f"Ran seeds {args.start}..{args.start + args.count - 1} "
          f"({args.count} episodes) in {elapsed:.1f}s -> {elapsed/args.count:.2f}s/episode")


if __name__ == "__main__":
    main()

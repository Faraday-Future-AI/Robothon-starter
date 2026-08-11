"""Batch data collection over randomised episodes.

For every episode the collector writes

    episode_XXX.jsonl   one JSON object per control step (state, action, sensors, phase)
    episode_XXX.json    the episode report (per-parcel success, IK residuals, seed)

and the whole run is summarised in `manifest.json`, so the dataset can be loaded
without re-running the simulator.

Example
-------
    python src/collect_dataset.py --episodes 10 --out output/dataset
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from task import TidyTask  # noqa: E402
from tidy_env import TidyEnv  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect tidy-up demonstrations in MuJoCo.")
    parser.add_argument("--episodes", type=int, default=5, help="number of episodes to record")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "output" / "dataset",
                        help="output directory")
    parser.add_argument("--seed", type=int, default=1000, help="seed of the first episode")
    parser.add_argument("--control-hz", type=float, default=50.0)
    parser.add_argument("--fixed-layout", action="store_true",
                        help="keep the MJCF start layout instead of randomising it")
    parser.add_argument("--video", type=Path, default=None,
                        help="record an mp4 of the first episode")
    parser.add_argument("--camera", default="overview", choices=("overview", "front", "wrist_cam"))
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = TidyEnv(control_hz=args.control_hz, record_video=args.video is not None,
                  camera=args.camera, log_trajectory=True)
    episodes: List[dict] = []
    started = time.time()

    for index in range(args.episodes):
        seed = args.seed + index
        env.reset(seed=seed, randomize=not args.fixed_layout)
        summary = TidyTask(env, verbose=False).run()
        summary["seed"] = seed
        summary["episode"] = index

        stem = "episode_" + str(index).zfill(3)
        trajectory_path = env.save_trajectory(out_dir / (stem + ".jsonl"))
        (out_dir / (stem + ".json")).write_text(json.dumps(summary, indent=2) + chr(10),
                                                encoding="utf-8")
        summary["trajectory"] = trajectory_path.name
        episodes.append(summary)
        print("[episode {:>3}] seed {:<5} delivered {}/{}  samples {}".format(
            index, seed, summary["delivered"], summary["parcels"], summary["control_samples"]))

        if args.video is not None and index == 0:
            print("[video] " + str(env.save_video(args.video)))
            env.renderer.close()
            env.renderer = None  # only the first episode is rendered

    delivered = sum(int(ep["delivered"]) for ep in episodes)
    attempted = sum(int(ep["parcels"]) for ep in episodes)
    ik_errors = [job["ik_position_error"] for ep in episodes for job in ep["jobs"]]
    manifest = {
        "task": "long-horizon-warehouse-tidy",
        "episodes": len(episodes),
        "parcels_attempted": attempted,
        "parcels_delivered": delivered,
        "delivery_rate": round(delivered / max(1, attempted), 3),
        "control_hz": args.control_hz,
        "total_control_samples": sum(int(ep["control_samples"]) for ep in episodes),
        "mean_ik_position_error_mm": round(1000.0 * float(np.mean(ik_errors)), 3) if ik_errors else None,
        "wall_clock_seconds": round(time.time() - started, 2),
        "mujoco_version": mujoco.__version__,
        "python_version": platform.python_version(),
        "schema": {
            "time": "simulation time in seconds",
            "phase": "state-machine phase label, e.g. red/descend",
            "qpos": "6 arm joint positions (rad)",
            "qvel": "6 arm joint velocities (rad/s)",
            "action": "6 joint position targets + 1 jaw opening target",
            "ee_position": "end-effector site position (m)",
            "ee_quaternion": "end-effector site orientation (w x y z)",
            "jaw_opening": "measured jaw opening (m)",
            "jaw_touch": "fingertip touch sensor forces (N)",
            "wrist_force": "wrist force sensor (N)",
            "parcels": "world position of every parcel (m)",
        },
        "records": episodes,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + chr(10), encoding="utf-8")
    print("[done] " + str(len(episodes)) + " episodes, delivery rate "
          + str(manifest["delivery_rate"]) + ", manifest -> " + str(manifest_path))

    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

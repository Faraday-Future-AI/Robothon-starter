#!/usr/bin/env python3
"""Generate a demonstration dataset with the scripted expert policy.

Every episode re-randomises the bench layout, cube friction and cube mass, then
records the full control stream. The result is a small imitation-learning
dataset: observations, actions, tactile signals and the expert's state label.

Examples
--------
    python scripts/collect_dataset.py --episodes 20
    python scripts/collect_dataset.py --episodes 5 --save-video 0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from binbot import (  # noqa: E402
    BinBotEnv,
    EnvConfig,
    PolicyState,
    SortingPolicy,
    TrajectoryWriter,
    VideoRecorder,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BinBot Sorter data collection")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--start-seed", type=int, default=1000)
    parser.add_argument("--max-seconds", type=float, default=110.0)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "dataset")
    parser.add_argument(
        "--save-video",
        type=int,
        default=1,
        help="record a video for the first N episodes (0 disables video)",
    )
    return parser.parse_args()


def run_episode(
    env: BinBotEnv,
    policy: SortingPolicy,
    writer: TrajectoryWriter,
    seed: int,
    recorder: VideoRecorder | None = None,
) -> dict:
    observation = env.reset(seed=seed)
    policy.reset()

    while not env.done:
        state = policy.act()
        action = np.concatenate(
            [env.arm.setpoint, [float(env.data.ctrl[env.gripper.act_id])]]
        )
        writer.append(observation, action, policy.info())
        observation = env.step()
        if recorder is not None:
            recorder.maybe_capture()
        if state is PolicyState.DONE:
            break

    summary = env.summary()
    summary.update(policy.stats.as_dict())
    summary["seed"] = seed
    return summary


def main() -> int:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    env = BinBotEnv(EnvConfig(max_episode_seconds=args.max_seconds))
    policy = SortingPolicy(env)

    index = []
    started = time.perf_counter()

    for episode in range(args.episodes):
        seed = args.start_seed + episode
        name = f"episode_{episode:04d}"
        writer = TrajectoryWriter(args.out, name)

        recorder = None
        if episode < args.save_video:
            recorder = VideoRecorder(
                env.model,
                env.data,
                output_path=args.out / f"{name}.mp4",
                fps=30,
                width=960,
                height=540,
            )

        summary = run_episode(env, policy, writer, seed, recorder)
        paths = writer.write(metadata=summary)
        if recorder is not None:
            recorder.close()

        summary["files"] = {key: str(value.name) for key, value in paths.items()}
        summary["n_steps"] = len(writer)
        index.append(summary)

        print(
            f"episode {episode + 1:>3}/{args.episodes}"
            f"  seed={seed}"
            f"  steps={len(writer):>5}"
            f"  sorted={summary['n_sorted']}/{summary['n_cubes']}"
            f"  success={summary['success']}"
        )

    elapsed = time.perf_counter() - started
    successes = sum(1 for entry in index if entry["success"])
    total_steps = sum(entry["n_steps"] for entry in index)

    manifest = {
        "episodes": args.episodes,
        "success_rate": round(successes / max(args.episodes, 1), 3),
        "total_control_steps": total_steps,
        "wall_clock_seconds": round(elapsed, 1),
        "control_hz": round(1.0 / env.control_dt, 1),
        "records": index,
    }
    manifest_path = args.out / "index.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("-" * 62)
    print(f"dataset directory : {args.out}")
    print(f"episodes          : {args.episodes}")
    print(f"success rate      : {manifest['success_rate'] * 100:.1f}%")
    print(f"control steps     : {total_steps}")
    print(f"manifest          : {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


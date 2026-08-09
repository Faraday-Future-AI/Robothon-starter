#!/usr/bin/env python3
"""Headless benchmark of the sorting policy over many randomised layouts.

No rendering is involved, so this is the quickest way for a reviewer to confirm
that the project actually works end to end:

    python scripts/evaluate.py --episodes 20

The script prints a per-episode table plus aggregate metrics and writes
outputs/evaluation.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from binbot import BinBotEnv, EnvConfig, PolicyState, SortingPolicy  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BinBot Sorter evaluation")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--max-seconds", type=float, default=110.0)
    parser.add_argument(
        "--out", type=Path, default=PROJECT_ROOT / "outputs" / "evaluation.json"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    env = BinBotEnv(EnvConfig(max_episode_seconds=args.max_seconds))
    policy = SortingPolicy(env)

    header = (
        f"{'ep':>3} {'seed':>5} {'sorted':>7} {'misplaced':>10} "
        f"{'dropped':>8} {'sim_s':>7} {'grasp_ok':>9} {'success':>8}"
    )
    print(header)
    print("-" * len(header))

    episodes = []
    started = time.perf_counter()

    for episode in range(args.episodes):
        seed = args.start_seed + episode
        env.reset(seed=seed)
        policy.reset()

        while not env.done:
            if policy.act() is PolicyState.DONE:
                break
            env.step()

        summary = env.summary()
        summary.update(policy.stats.as_dict())
        summary["seed"] = seed
        attempts = max(summary["grasp_attempts"], 1)
        summary["grasp_success_rate"] = round(
            summary["grasp_successes"] / attempts, 3
        )
        episodes.append(summary)

        print(
            f"{episode:>3} {seed:>5} "
            f"{summary['n_sorted']}/{summary['n_cubes']:<5} "
            f"{summary['n_misplaced']:>10} {summary['n_dropped']:>8} "
            f"{summary['sim_time']:>7.1f} "
            f"{summary['grasp_success_rate']:>9.2f} "
            f"{str(summary['success']):>8}"
        )

    elapsed = time.perf_counter() - started
    n = max(len(episodes), 1)
    total_cubes = sum(e["n_cubes"] for e in episodes)
    total_sorted = sum(e["n_sorted"] for e in episodes)

    aggregate = {
        "episodes": len(episodes),
        "episode_success_rate": round(sum(e["success"] for e in episodes) / n, 3),
        "cube_sort_rate": round(total_sorted / max(total_cubes, 1), 3),
        "mean_grasp_success_rate": round(
            statistics.fmean(e["grasp_success_rate"] for e in episodes) if episodes else 0.0,
            3,
        ),
        "mean_sim_seconds": round(
            statistics.fmean(e["sim_time"] for e in episodes) if episodes else 0.0, 2
        ),
        "total_misplaced": sum(e["n_misplaced"] for e in episodes),
        "total_dropped": sum(e["n_dropped"] for e in episodes),
        "wall_clock_seconds": round(elapsed, 1),
        "control_hz": round(1.0 / env.control_dt, 1),
    }

    print("-" * len(header))
    print(json.dumps(aggregate, indent=2))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"aggregate": aggregate, "episodes": episodes}, indent=2),
        encoding="utf-8",
    )
    print(f"report written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


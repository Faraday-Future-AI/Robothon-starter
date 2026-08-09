#!/usr/bin/env python3
"""Headless autonomous run of the SortSense sorting task.

    python run_autonomous.py                  # deterministic scene from the MJCF
    python run_autonomous.py --randomize      # random hidden masses + parcel jitter
    python run_autonomous.py --episodes 5 --json outputs/eval.json

Exit code is 0 when every parcel was classified and placed correctly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sortsense import SortSenseCell, SortingTask, TaskConfig

HERE = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SortSense autonomous sorting run")
    parser.add_argument("--model", default=str(HERE / "scene.xml"),
                        help="path to the MJCF scene")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--episodes", type=int, default=1, help="number of episodes")
    parser.add_argument("--randomize", action="store_true",
                        help="randomise hidden masses and parcel placement")
    parser.add_argument("--threshold", type=float, default=0.20,
                        help="LIGHT/HEAVY decision boundary in kg")
    parser.add_argument("--json", dest="json_path", default=None,
                        help="write the per-episode results to this JSON file")
    parser.add_argument("--quiet", action="store_true", help="suppress phase logging")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    cell = SortSenseCell(args.model, seed=args.seed)
    config = TaskConfig(mass_threshold=args.threshold, verbose=not args.quiet)

    episodes = []
    all_ok = True
    for episode in range(args.episodes):
        cell.reset(randomize=args.randomize, seed=args.seed + episode)
        result = SortingTask(cell, config).run()
        print()
        print(f"=== episode {episode} " + "=" * 40)
        print(result.report())
        print()
        payload = result.to_dict()
        payload["episode"] = episode
        payload["seed"] = args.seed + episode
        payload["randomized"] = bool(args.randomize)
        episodes.append(payload)
        all_ok &= (result.classification_accuracy == 1.0 and result.placement_rate == 1.0)

    if args.json_path:
        out = Path(args.json_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"episodes": episodes}, indent=2) + "\n",
                       encoding="utf-8")
        print(f"[ok] results written to {out}")

    if args.episodes > 1:
        accuracy = sum(e["classification_accuracy"] for e in episodes) / len(episodes)
        placement = sum(e["placement_rate"] for e in episodes) / len(episodes)
        print(f"mean classification accuracy over {args.episodes} episodes: "
              f"{accuracy * 100:.1f} %")
        print(f"mean placement success   over {args.episodes} episodes: "
              f"{placement * 100:.1f} %")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

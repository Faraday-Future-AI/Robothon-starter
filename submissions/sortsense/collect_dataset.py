#!/usr/bin/env python3
"""Generate a demonstration dataset by running the autonomous controller.

    python collect_dataset.py --episodes 10 --out outputs/dataset
    python collect_dataset.py --episodes 4 --camera wrist --camera-every 25

Each episode is stored in its own folder (`meta.json`, `steps.jsonl`,
`result.json` and optionally `frames.npz`), which is a convenient format for
behaviour cloning: every JSONL line already contains the observation *and* the
position-actuator command that was applied at that instant.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sortsense import EpisodeLogger, SortSenseCell, SortingTask, TaskConfig

HERE = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SortSense dataset collection")
    parser.add_argument("--model", default=str(HERE / "scene.xml"))
    parser.add_argument("--out", default=str(HERE / "outputs" / "dataset"))
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--decimation", type=int, default=10,
                        help="log one record every N physics steps (10 -> 100 Hz)")
    parser.add_argument("--camera", default=None,
                        choices=[None, "overview", "front", "wrist"],
                        help="also store RGB(+depth) frames from this camera")
    parser.add_argument("--camera-every", type=int, default=50)
    parser.add_argument("--no-depth", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)

    cell = SortSenseCell(args.model, seed=args.seed)
    config = TaskConfig(verbose=not args.quiet)

    index = []
    for episode in range(args.episodes):
        cell.reset(randomize=True, seed=args.seed + episode)
        task = SortingTask(cell, config)
        logger = EpisodeLogger(
            root / f"ep_{episode:03d}", cell,
            decimation=args.decimation,
            camera=args.camera,
            camera_every=args.camera_every,
            capture_depth=not args.no_depth,
            phase_fn=lambda: task.phase,
        )
        with cell.hooked(logger):
            result = task.run()
        logger.write_result(result.to_dict())
        stats = logger.close()
        stats["episode"] = episode
        stats["seed"] = args.seed + episode
        stats["classification_accuracy"] = result.classification_accuracy
        stats["placement_rate"] = result.placement_rate
        index.append(stats)
        print(f"[ok] episode {episode}: {stats['records']} records, "
              f"{stats['frames']} frames, "
              f"accuracy {result.classification_accuracy * 100:.0f} %")

    (root / "index.json").write_text(json.dumps({"episodes": index}, indent=2) + "\n",
                                     encoding="utf-8")
    total = sum(entry["records"] for entry in index)
    print(f"[ok] {args.episodes} episodes, {total} logged transitions -> {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

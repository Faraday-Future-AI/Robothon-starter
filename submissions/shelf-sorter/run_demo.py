"""Run one full ShelfSorter episode.

The same command produces every deliverable of the submission:

    python run_demo.py                       # video + dataset + report
    python run_demo.py --no-video            # headless dataset generation
    python run_demo.py --episodes 20 --no-video --dataset data/train.jsonl

Usage details are in README.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shelf_sorter import (  # noqa: E402  (path setup must run first)
    DifferentialIK,
    EnvConfig,
    EpisodeRecorder,
    IKConfig,
    PlannerConfig,
    RecorderConfig,
    ShelfSorterEnv,
    SortingPlanner,
)
from shelf_sorter.env import ARM_JOINTS  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ShelfSorter sorting episode.")
    parser.add_argument("--seed", type=int, default=0, help="layout randomisation seed")
    parser.add_argument("--episodes", type=int, default=1, help="number of episodes to run")
    parser.add_argument("--max-seconds", type=float, default=60.0, help="simulated time budget")
    parser.add_argument("--settle-seconds", type=float, default=1.5,
                        help="extra simulated time after the last stage")
    parser.add_argument("--video", type=Path, default=Path("media/demo.mp4"),
                        help="output demo video path")
    parser.add_argument("--no-video", action="store_true", help="skip video rendering")
    parser.add_argument("--dataset", type=Path, default=Path("data/episode.jsonl"),
                        help="output trajectory dataset path")
    parser.add_argument("--no-dataset", action="store_true", help="skip dataset writing")
    parser.add_argument("--images", type=Path, default=None,
                        help="optional directory for wrist-camera RGB frames")
    parser.add_argument("--report", type=Path, default=Path("data/report.json"),
                        help="output run report path")
    parser.add_argument("--camera", type=str, default="cinematic",
                        choices=("cinematic", "front", "topdown", "wrist_cam"))
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--order", type=str, default="red,green,blue",
                        help="comma separated parcel order")
    parser.add_argument("--no-randomise", action="store_true",
                        help="disable layout randomisation")
    return parser.parse_args(argv)


def run_episode(args: argparse.Namespace, index: int) -> dict:
    env = ShelfSorterEnv(
        EnvConfig(
            seed=args.seed + index,
            randomise_layout=not args.no_randomise,
        )
    )
    ik = DifferentialIK(env.model, "ee_site", ARM_JOINTS, IKConfig())
    planner = SortingPlanner(
        env, ik, PlannerConfig(), order=tuple(c.strip() for c in args.order.split(",") if c.strip())
    )

    suffix = "" if args.episodes == 1 else "_" + str(index).zfill(3)

    def with_suffix(path: Path | None) -> Path | None:
        if path is None or not suffix:
            return path
        return path.with_name(path.stem + suffix + path.suffix)

    recorder = EpisodeRecorder(
        env.model,
        RecorderConfig(
            video_path=None if args.no_video else with_suffix(args.video),
            dataset_path=None if args.no_dataset else with_suffix(args.dataset),
            image_dir=args.images,
            camera=args.camera,
            width=args.width,
            height=args.height,
            fps=args.fps,
        ),
    )

    print("[episode " + str(index) + "] control rate: " + str(round(1.0 / env.control_dt, 1)) + " Hz")

    finished_at = None
    stage = "start"
    recorder.capture(env.data, env.time)

    while env.time < args.max_seconds:
        stage = planner.step()
        action = np.array(env.data.ctrl, dtype=float)
        observation = env.step()

        recorder.log_step(observation, stage, action)
        recorder.save_wrist_image(env.data)
        recorder.capture(env.data, env.time)

        if planner.finished:
            if finished_at is None:
                finished_at = env.time
            elif env.time - finished_at > args.settle_seconds:
                break

    summary = planner.summary()
    summary["seed"] = args.seed + index
    summary["simulated_seconds"] = round(env.time, 3)
    summary["video_frames"] = recorder.frames_written
    summary["wrist_images"] = recorder.images_written
    summary["final_ee_pos"] = env.ee_pos.round(4).tolist()

    recorder.close(metadata={"seed": summary["seed"], "order": args.order})

    sorted_count = summary["parcels_sorted"]
    total = summary["parcels_total"]
    print("[episode " + str(index) + "] sorted " + str(sorted_count) + "/" + str(total) +
          " parcels in " + str(summary["simulated_seconds"]) + " simulated seconds")
    return summary


def main(argv=None) -> int:
    args = parse_args(argv)
    summaries = [run_episode(args, index) for index in range(args.episodes)]

    total_sorted = sum(item["parcels_sorted"] for item in summaries)
    total_parcels = sum(item["parcels_total"] for item in summaries)
    report = {
        "episodes": len(summaries),
        "parcels_sorted": total_sorted,
        "parcels_total": total_parcels,
        "success_rate": round(total_sorted / max(1, total_parcels), 4),
        "per_episode": summaries,
    }

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("report written to " + str(args.report))

    print("overall success rate: " + str(report["success_rate"]))
    return 0 if total_sorted == total_parcels else 1


if __name__ == "__main__":
    raise SystemExit(main())

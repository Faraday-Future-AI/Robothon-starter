"""Run the Long-Horizon Warehouse Tidy demo end to end.

Examples
--------
    python src/run_demo.py                                   # headless, logs a trajectory
    python src/run_demo.py --randomize --seed 7              # randomised parcel layout
    python src/run_demo.py --video media/demo.mp4            # record the submission video

The process exit code is 0 only when every parcel ended up in its bin, so the
script doubles as a regression test.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from task import TidyTask  # noqa: E402
from tidy_env import SCENE_PATH, TidyEnv  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MuJoCo warehouse tidy-up demo.")
    parser.add_argument("--seed", type=int, default=0, help="seed of the layout randomiser")
    parser.add_argument("--randomize", action="store_true",
                        help="scatter the parcels over the bench before starting")
    parser.add_argument("--video", type=Path, default=None, metavar="PATH",
                        help="write an mp4 of the run (needs imageio + imageio-ffmpeg)")
    parser.add_argument("--camera", default="overview",
                        choices=("overview", "front", "wrist_cam"), help="camera used for the video")
    parser.add_argument("--log", type=Path, default=PROJECT_ROOT / "output" / "trajectory.jsonl",
                        help="JSONL trajectory log ('none' disables logging)")
    parser.add_argument("--report", type=Path, default=PROJECT_ROOT / "output" / "report.json",
                        help="JSON scoring report ('none' disables it)")
    parser.add_argument("--control-hz", type=float, default=50.0, help="control frequency")
    parser.add_argument("--fps", type=float, default=25.0, help="video frame rate")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--quiet", action="store_true", help="suppress per-phase progress output")
    return parser


def _disabled(path: Optional[Path]) -> bool:
    return path is None or str(path).lower() in ("none", "off", "")


def print_summary(summary: dict) -> None:
    header = "parcel     attempts  touch L/R (N)   IK err (mm)  delivered"
    print("")
    print(header)
    print("-" * len(header))
    for job in summary["jobs"]:
        print("{:<10} {:>8}  {:>6.2f}/{:<6.2f}  {:>10.2f}   {}".format(
            job["parcel"], job["attempts"], job["touch_left"], job["touch_right"],
            1000.0 * job["ik_position_error"], "yes" if job["delivered"] else "no"))
    print("-" * len(header))
    print("delivered {}/{}  |  simulated {} s  |  {} control samples".format(
        summary["delivered"], summary["parcels"], summary["simulated_seconds"],
        summary["control_samples"]))


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    print("[setup] loading " + str(SCENE_PATH))
    env = TidyEnv(scene_path=SCENE_PATH, control_hz=args.control_hz,
                  record_video=not _disabled(args.video), camera=args.camera,
                  width=args.width, height=args.height, video_fps=args.fps,
                  log_trajectory=not _disabled(args.log))
    print("[setup] {} DoF, {} actuators, {} sensors, {} Hz control".format(
        env.model.nv, env.model.nu, env.model.nsensor, int(env.control_hz)))

    env.reset(seed=args.seed, randomize=args.randomize)
    task = TidyTask(env, verbose=not args.quiet)

    started = time.time()
    summary = task.run()
    summary["wall_clock_seconds"] = round(time.time() - started, 2)
    summary["seed"] = args.seed
    summary["randomized"] = bool(args.randomize)

    if not _disabled(args.log):
        print("[out] trajectory -> " + str(env.save_trajectory(args.log)))
    if not _disabled(args.report):
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(summary, indent=2) + chr(10), encoding="utf-8")
        print("[out] report     -> " + str(report_path))
    if not _disabled(args.video):
        print("[out] video      -> " + str(env.save_video(args.video)))

    print_summary(summary)
    env.close()
    return 0 if summary["delivered"] == summary["parcels"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

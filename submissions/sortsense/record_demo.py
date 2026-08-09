#!/usr/bin/env python3
"""Render the SortSense demo video by running the submitted controller.

    python record_demo.py                       # ~100 s mp4 in outputs/
    python record_demo.py --camera wrist        # gripper point of view
    python record_demo.py --show-contacts       # draw MuJoCo contact forces

Every frame comes from `mujoco.Renderer` while the real control loop is running,
so the video is a faithful recording of the submitted code rather than an edit.
Episode 0 uses the masses stored in `scene.xml`; later episodes randomise the
hidden masses and the parcel placement.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sortsense import SortSenseCell, SortingTask, TaskConfig, VideoRecorder

HERE = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Record the SortSense demo video")
    parser.add_argument("--model", default=str(HERE / "scene.xml"))
    parser.add_argument("--output", default=str(HERE / "outputs" / "sortsense_demo.mp4"))
    parser.add_argument("--camera", default="overview",
                        choices=["overview", "front", "wrist"])
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--speed", type=float, default=1.0,
                        help="playback speed relative to simulated time")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--no-hud", action="store_true", help="disable the text overlay")
    parser.add_argument("--show-contacts", action="store_true",
                        help="visualise contact points and forces")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    cell = SortSenseCell(args.model, seed=args.seed)
    config = TaskConfig(verbose=True)

    # One task object per episode, kept in a holder so the HUD closure below always
    # reads the task that is currently running.
    current = {"episode": 0, "task": SortingTask(cell, config)}

    def hud_lines():
        task = current["task"]
        left, right = cell.touch
        force = float(np.linalg.norm(cell.sensor("wrist_force")))
        lines = [
            f"episode {current['episode']}   sim time {cell.data.time:6.2f} s",
            f"phase    {task.phase}",
            f"jaw gap  {cell.gripper_width * 2000:5.1f} mm"
            f"   touch L/R {left:5.2f} / {right:5.2f} N",
            f"wrist |F| {force:6.2f} N   tare {task.tare_force:5.2f} N",
        ]
        if task.last_estimate is not None:
            verdict = "HEAVY" if task.last_estimate >= config.mass_threshold else "LIGHT"
            lines.append(f"estimate {task.last_estimate * 1000:5.0f} g  ->  {verdict}")
        return lines

    recorder = VideoRecorder(
        args.output, cell,
        camera=args.camera, width=args.width, height=args.height,
        fps=args.fps, speed=args.speed, hud=not args.no_hud,
        info_fn=hud_lines, show_contacts=args.show_contacts,
    )

    results = []
    try:
        with cell.hooked(recorder):
            for episode in range(args.episodes):
                cell.reset(randomize=episode > 0, seed=args.seed + episode)
                current["episode"] = episode
                current["task"] = SortingTask(cell, config)
                recorder.hold_frames(args.fps)          # 1 s establishing shot
                outcome = current["task"].run()
                recorder.hold_frames(int(1.5 * args.fps))   # let the result be read
                print()
                print(f"=== episode {episode} " + "=" * 40)
                print(outcome.report())
                print()
                payload = outcome.to_dict()
                payload["episode"] = episode
                results.append(payload)
    finally:
        info = recorder.close()

    print(f"[ok] video   : {info['path']}  ({info['frames']} frames, "
          f"{info['duration_s']} s @ {info['fps']} fps)")

    summary = Path(args.output).with_suffix(".json")
    summary.write_text(json.dumps({"video": info, "episodes": results}, indent=2) + "\n",
                       encoding="utf-8")
    print(f"[ok] metrics : {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

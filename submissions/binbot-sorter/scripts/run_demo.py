#!/usr/bin/env python3
"""Run the autonomous BinBot sorting demo and record the submission video.

Examples
--------
    python scripts/run_demo.py                      # record outputs/binbot_demo.mp4
    python scripts/run_demo.py --seed 7 --no-video  # fast headless sanity run
    MUJOCO_GL=egl python scripts/run_demo.py        # headless server rendering
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from binbot import BinBotEnv, EnvConfig, PolicyState, SortingPolicy, VideoRecorder  # noqa: E402


# The clip cuts to the wrist camera during the delicate phases so a reviewer can
# see the pads closing on the cube, then back to the wide shot for transport.
WRIST_STATES = {PolicyState.DESCEND, PolicyState.CLOSE}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BinBot Sorter autonomous demo")
    parser.add_argument("--seed", type=int, default=3, help="layout / physics seed")
    parser.add_argument("--duration", type=float, default=110.0,
                        help="maximum simulated seconds")
    parser.add_argument("--fps", type=int, default=30, help="video frame rate")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--video", type=Path,
                        default=PROJECT_ROOT / "outputs" / "binbot_demo.mp4")
    parser.add_argument("--no-video", action="store_true",
                        help="skip rendering (useful for a quick logic check)")
    parser.add_argument("--fixed-layout", action="store_true",
                        help="use the cube layout baked into the MJCF")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    config = EnvConfig(
        seed=args.seed,
        randomize_layout=not args.fixed_layout,
        max_episode_seconds=args.duration,
    )
    env = BinBotEnv(config)
    policy = SortingPolicy(env)

    env.reset(seed=args.seed)
    policy.reset()

    recorder = None
    if not args.no_video:
        recorder = VideoRecorder(
            env.model,
            env.data,
            output_path=args.video,
            fps=args.fps,
            width=args.width,
            height=args.height,
            camera="overview",
        )
        recorder.capture()  # hold on the initial scene for one frame

    print(f"model timestep      : {env.model.opt.timestep * 1000:.1f} ms")
    print(f"control frequency   : {1.0 / env.control_dt:.0f} Hz")
    print(f"actuators / sensors : {env.model.nu} / {env.model.nsensor}")
    print(f"cubes to sort       : {len(env.cube_names)}")
    print("-" * 62)

    previous_state = None
    wall_start = time.perf_counter()

    while not env.done:
        state = policy.act()
        env.step()

        if state is not previous_state and not args.quiet:
            print(
                f"[{env.sim_time:6.2f}s] {state.value:<12}"
                f" target={policy.target_cube or '-':<12}"
                f" sorted={len(env.sorted_names)}/{len(env.cube_names)}"
            )
            previous_state = state

        if recorder is not None:
            recorder.switch_camera("wrist_cam" if state in WRIST_STATES else "overview")
            recorder.maybe_capture()

        if state is PolicyState.DONE:
            break

    wall_elapsed = time.perf_counter() - wall_start
    summary = env.summary()
    summary.update(policy.stats.as_dict())
    summary["wall_clock_seconds"] = round(wall_elapsed, 2)
    summary["realtime_factor"] = round(env.sim_time / max(wall_elapsed, 1e-6), 2)

    print("-" * 62)
    print(json.dumps(summary, indent=2))

    if recorder is not None:
        # a couple of extra frames so the final tidy bench is visible
        recorder.switch_camera("overview")
        for _ in range(args.fps):
            env.step()
            recorder.capture()
        written = recorder.close()
        print(f"video written to    : {written}")

    report = PROJECT_ROOT / "outputs" / "demo_summary.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"summary written to  : {report}")

    return 0 if summary["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())


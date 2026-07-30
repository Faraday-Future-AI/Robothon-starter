"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .mission import Mission
from .rendering import LiveViewer, VideoRecorder
from .simulation import PROJECT_ROOT, Simulation


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        prog="python -m industrial_inspector",
        description="Run the governance-aware autonomous MuJoCo industrial inspection rover.",
    )
    result.add_argument(
        "--scenario",
        choices=("standard", "governance_breach", "critical_hazard"),
        default="standard",
        help="Deterministic mission scenario to execute.",
    )
    display = result.add_mutually_exclusive_group()
    display.add_argument("--render", action="store_true", help="Open the interactive MuJoCo viewer.")
    display.add_argument("--headless", action="store_true", help="Run without a window (default).")
    result.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    result.add_argument("--seed", type=int, default=None, help="Override the scenario's deterministic seed.")
    result.add_argument(
        "--max-sim-time",
        "--max-time",
        dest="max_sim_time",
        type=float,
        default=260.0,
        help="Maximum simulated mission time in seconds.",
    )
    result.add_argument(
        "--record-video",
        nargs="?",
        const="scenario.mp4",
        metavar="PATH",
        help="Record an overlaid MP4, optionally to PATH.",
    )
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.render and sys.platform == "darwin" and "MJPYTHON_BIN" not in os.environ:
        mjpython = Path(sys.executable).with_name("mjpython")
        if not mjpython.exists():
            raise SystemExit("Interactive rendering on macOS requires the `mjpython` executable installed with MuJoCo.")
        os.execv(str(mjpython), [str(mjpython), "-m", "industrial_inspector", *sys.argv[1:]])
    viewer = None
    mission = Mission(
        args.scenario,
        output_dir=args.output_dir,
        max_time=args.max_sim_time,
        verbose=True,
        seed=args.seed,
    )
    callbacks = []
    if args.render:
        viewer = LiveViewer(mission.sim)
        callbacks.append(viewer)
    recorder = None
    if args.record_video:
        video_path = Path(args.record_video)
        if not video_path.is_absolute() and video_path.parent == Path("."):
            video_path = args.output_dir / video_path
        recorder = VideoRecorder(mission.sim, video_path, fps=10, simulation_fps=10)
        callbacks.append(recorder)
    if callbacks:
        mission.frame_callback = lambda simulation, context: [
            callback(simulation, context) for callback in callbacks
        ]
    try:
        report = mission.run()
    finally:
        if viewer:
            viewer.close()
        if recorder:
            recorder.close()
    print(mission.metrics.scorecard())
    print(json.dumps({"report": str(args.output_dir / f"{args.scenario}_report.json")}, indent=2))
    expected = "STOP_AND_ESCALATE" if args.scenario == "critical_hazard" else "MISSION_COMPLETE"
    return 0 if report["metrics"]["final_mission_status"] == expected else 2

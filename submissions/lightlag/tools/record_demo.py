#!/usr/bin/env python3
"""Film a real run of the shared-autonomy mode.

    python tools/record_demo.py --seed 5 --out out/lightlag_demo.mp4

The recorder hangs off Episode.observer, so the footage comes from the same code
path the results table is produced by. There is no scripted playback: if the
controller fumbles on the day, the fumble is in the video.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lightlag.modes import MODES  # noqa: E402
from lightlag.record import Recorder  # noqa: E402
from lightlag.render import SceneRenderer  # noqa: E402
from lightlag.task import Episode, EpisodeConfig  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--mode", default="shared", choices=sorted(MODES))
    ap.add_argument("--camera", default="over_shoulder")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", default="out/lightlag_demo.mp4")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    episode = Episode()
    cfg = EpisodeConfig.sample(args.seed)
    episode.reset(cfg)
    renderer = SceneRenderer(episode.scene, 1280, 720)
    recorder = Recorder(episode, renderer, fps=args.fps)

    print(
        f"seed {args.seed}: faulty={cfg.faulty} decoy={cfg.decoy} "
        f"visibility={cfg.visibility:.2f} round-trip={2 * cfg.latency:.1f}s "
        f"current={cfg.current_speed:.2f} m/s"
    )

    # Caption tracking: mirror whatever the running system last said about itself.
    state = {"skills": None, "auto": None, "seen": 0}

    def observe():
        log = None
        if state["skills"] is not None and state["skills"].log:
            log = state["skills"].log[-1]
        if state["auto"] is not None and state["auto"].log:
            log = state["auto"].log[-1]
        if log:
            recorder.caption = log
        recorder.maybe_capture(args.camera)

    episode.observer = observe

    # Reach into the mode's objects for captions without changing its behaviour.
    import lightlag.modes as modes_mod

    original_autonomy = modes_mod.Autonomy

    class TracedAutonomy(original_autonomy):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            state["auto"] = self
            state["skills"] = self.skills

    modes_mod.Autonomy = TracedAutonomy
    try:
        started = time.time()
        result = MODES[args.mode](episode, renderer, np.random.default_rng(args.seed))
    finally:
        modes_mod.Autonomy = original_autonomy

    mt = result.metrics
    print(
        f"\n{args.mode}: success={mt.success} stages="
        f"{int(mt.unlocked)}{int(mt.extracted)}{int(mt.seated)} "
        f"wrong_part={mt.wrong_part} abstained={mt.abstained} "
        f"damage={mt.damage_events} peak={mt.peak_hardware_force:.0f}N "
        f"duration={mt.duration:.0f}s queries={mt.queries}"
    )
    for line in result.log:
        print("   ", line)

    # A couple of seconds of the finished state so the ending reads.
    recorder.caption = (
        f"{args.mode.upper()}: "
        + ("MISSION COMPLETE" if mt.success else ("ABSTAINED" if mt.abstained else "INCOMPLETE"))
        + f"  PEAK {mt.peak_hardware_force:.0f}N  {mt.duration:.0f}S"
    )
    for _ in range(args.fps * 2):
        recorder.capture(args.camera)

    path = recorder.write(args.out)
    print(f"\nwrote {path}  ({len(recorder.frames)} frames, {time.time() - started:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

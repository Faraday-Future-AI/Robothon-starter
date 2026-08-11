#!/usr/bin/env python3
"""Film a real guarded run, with the monitor's evidence on screen.

    python tools/record_demo.py --seed 8 --out out/backstop_demo.mp4

The recorder hangs off Episode.observer, so the footage comes from the same code
path the results table does. Nothing is staged.
"""
from __future__ import annotations
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backstop.modes import MODES                        # noqa: E402
from backstop.record import Recorder                    # noqa: E402
from backstop.render import SceneRenderer               # noqa: E402
from backstop.task import Episode, EpisodeConfig        # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=8)
    ap.add_argument("--mode", default="guarded", choices=sorted(MODES))
    ap.add_argument("--fault", default=None, choices=[None, "none", "slip", "jam", "fade"])
    ap.add_argument("--camera", default="cinematic")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", default="out/backstop_demo.mp4")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    ep = Episode()
    cfg = EpisodeConfig.sample(args.seed)
    if args.fault:
        cfg.fault = args.fault
    ep.reset(cfg)
    ep.mode_label = args.mode
    renderer = SceneRenderer(ep.cell, 1280, 720)
    rec = Recorder(ep, renderer, fps=args.fps)
    print(f"seed {args.seed}: fault={cfg.fault} part={cfg.fault_part} joint=j{cfg.fault_joint+1}")

    seen = {"alarms": 0}

    def observe():
        mon = ep.monitor
        if mon is not None and len(mon.alarms) > seen["alarms"]:
            seen["alarms"] = len(mon.alarms)
            a = mon.alarms[-1]
            rec.flash(f"ALARM: {a.kind.upper().replace('_',' ')}")
            rec.caption = f"{a.kind}: {a.evidence}"
        rec.maybe_capture(args.camera)

    ep.observer = observe
    t0 = time.time()
    result = MODES[args.mode](ep, None)
    m = result.metrics
    print(f"\n{args.mode}: seated={m.seated}/3 complete={m.complete} detected={m.detected} "
          f"latency={m.detect_latency:.1f}s false_alarms={m.false_alarms} "
          f"recoveries={m.recoveries} safe_stop={m.safe_stop} damage={m.damage_events}")
    for line in result.log:
        print("   ", line)

    rec.caption = (
        f"{args.mode.upper()} / FAULT {cfg.fault.upper()}: "
        + (f"COMPLETE {m.seated}/3" if m.complete else
           ("SAFE STOP" if m.safe_stop else f"INCOMPLETE {m.seated}/3"))
    )
    rec.banner = ""
    for _ in range(args.fps * 2):
        rec.capture(args.camera)
    print(f"\nwrote {rec.write(args.out)}  ({len(rec.frames)} frames, {time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

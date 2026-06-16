#!/usr/bin/env python3
"""
FF Tripod Dexterous Hand — grasp, lift, and in-hand reorientation in MuJoCo.

Headless run, print + save metrics:
    python run.py

Randomized cube start pose (probe grasp robustness):
    python run.py --seed 3

Sweep many seeds and report the success rate:
    python run.py --sweep 12

Flags:
    --duration 14    total simulated seconds
    --reorient 2.6   target wrist-roll (rad) for the in-hand reorientation

To render the demo video, use:  python render_demo.py
"""
from __future__ import annotations
import argparse, json, sys
import mujoco

from sim import run_episode, randomize_object


def load(model="hand.xml"):
    m = mujoco.MjModel.from_xml_path(model)
    return m, mujoco.MjData(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=14.0)
    ap.add_argument("--reorient", type=float, default=2.6)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--sweep", type=int, default=0, help="run N seeds and report success rate")
    ap.add_argument("--telemetry", default="telemetry.json")
    ap.add_argument("--model", default="hand.xml")
    args = ap.parse_args()

    if args.sweep:
        wins = 0
        for s in range(args.sweep):
            m, d = load(args.model)
            randomize_object(m, d, s)
            mujoco.mj_forward(m, d)
            met, _ = run_episode(m, d, duration=args.duration, reorient=args.reorient,
                                 collect_trace=False)
            wins += met["success"]
            print("seed %2d: %s  lift=%3.0fmm  reorient=%4.0fdeg"
                  % (s, "OK " if met["success"] else "x  ",
                     met["max_lift_height_m"] * 1000, met["reorient_in_hand_deg"]))
        print("\n==== %d / %d succeeded (%.0f%%) ====" % (wins, args.sweep, 100 * wins / args.sweep))
        return 0 if wins == args.sweep else 1

    m, d = load(args.model)
    if args.seed is not None:
        randomize_object(m, d, args.seed)
    mujoco.mj_forward(m, d)
    metrics, trace = run_episode(m, d, duration=args.duration, reorient=args.reorient)
    with open(args.telemetry, "w") as f:
        json.dump({"metrics": metrics, "trace": trace}, f, indent=2)

    print(json.dumps(metrics, indent=2))
    print("\nRESULT:", "SUCCESS" if metrics["success"] else "INCOMPLETE",
          "- grasped, lifted %.0f mm, reoriented %.0f deg in hand"
          % (metrics["max_lift_height_m"] * 1000, metrics["reorient_in_hand_deg"]))
    print("telemetry written to", args.telemetry)
    return 0 if metrics["success"] else 1


if __name__ == "__main__":
    sys.exit(main())

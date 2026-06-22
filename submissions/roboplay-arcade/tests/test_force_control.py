"""Tests for the closed-loop grip-force control that the egg-crane game is built on.

Runnable two ways:
    pytest tests/                # if pytest is installed
    python tests/test_force_control.py   # plain-python fallback, no dependency

These assert the *physics* claims the submission makes, so the README numbers can be
trusted: the regulator tracks a force target, a gentle controlled close stays well below
a slam, and the same-object crush ablation comes out the way the README reports it.
"""
from __future__ import annotations
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from roboplay import scene as S, measure as M
from roboplay.robot import Robot
from roboplay.games import eggcrane as G


def _grasp_block(target, open_loop=False):
    """Build a single tile, descend onto it, run the grip regulator, return its report."""
    spec = S.base_spec()
    S.add_box_body(spec, "blk", (0.45, 0.0, S.TABLE_H + 0.013), (0.026, 0.020, 0.013),
                   rgba=(0.8, 0.5, 0.3, 1), mass=0.05, friction=(1.7, 0.05, 0.003))
    m = spec.compile()
    r = Robot(m)
    r.reset()
    M.settle(m, r.d)
    r.gripper(True)
    r.move_to([0.45, 0.0, S.TABLE_H + 0.013 + 0.13], settle=130)
    r.move_to([0.45, 0.0, S.TABLE_H + 0.013], settle=120, reach_tol=6e-3)
    return r.grip_to_force("blk", target, approach_step=12, max_ticks=200, open_loop=open_loop)


def test_regulator_tracks_target():
    """The closed-loop grip settles to the commanded force (low steady-state error)."""
    for target in (1.0, 1.5, 2.0):
        g = _grasp_block(target)
        assert abs(g["final_N"] - target) < 0.3, f"target {target}: final {g['final_N']}"


def test_gentle_close_beats_slam():
    """A controlled close peaks far below a blind slam — the core dexterity claim."""
    closed = _grasp_block(1.5, open_loop=False)
    slam = _grasp_block(1.5, open_loop=True)
    assert closed["peak_N"] < 2.5, f"controlled close peaked {closed['peak_N']} N"
    assert slam["peak_N"] > 3.0, f"slam only reached {slam['peak_N']} N"
    assert slam["peak_N"] - closed["peak_N"] > 1.0


def test_eggcrane_crush_ablation():
    """Same block, both modes: closed-loop is delivered intact, open-loop cracks it."""
    intact_closed = cracked_open = 0
    for seed in range(5):
        _m, r, ctx = G.build(seed)
        raw_c = G.play(r, ctx, open_loop=False)
        _m, r, ctx = G.build(seed)
        raw_o = G.play(r, ctx, open_loop=True)
        assert raw_c["placed"] and raw_o["placed"], f"seed {seed}: block not placed"
        intact_closed += (not raw_c["cracked"])
        cracked_open += raw_o["cracked"]
    assert intact_closed == 5, f"closed-loop intact on {intact_closed}/5"
    assert cracked_open == 5, f"open-loop cracked on {cracked_open}/5"


def test_wrist_ft_reads_disturbance():
    """The wrist force/torque sensor registers the mid-hold load spike (it isn't dead)."""
    _m, r, ctx = G.build(0)
    raw = G.play(r, ctx, open_loop=False)
    assert raw["wrist_delta_N"] > 0.3, f"wrist saw only {raw['wrist_delta_N']} N of the tug"


def _main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_main())

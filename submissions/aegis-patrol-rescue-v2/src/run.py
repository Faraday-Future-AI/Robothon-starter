"""CLI entry point for the patrol task.

Usage:
    python -m src.run --task patrol --seed 42
    python -m src.run --task approach
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

from .controller import BaseController, decide_command
from .fsm import FSM
from .scene import build_scene
from .sensors import read_sensors

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aegis patrol-rescue closed-loop task")
    parser.add_argument("--task", default="patrol", choices=["patrol", "approach", "all"])
    parser.add_argument("--seed", type=int, default=42, help="numpy seed (for reproducibility)")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    np.random.seed(args.seed)
    model, data = build_scene()
    ctrl = BaseController(model, x0=-1.5, y0=0.0, yaw0=0.0)
    ctrl.write_to(data)
    ctrl.apply_stand_pose(data)
    mujoco.mj_forward(model, data)

    fsm = FSM()
    sim_hz = 500
    n = int(args.duration * sim_hz)
    dt = 1.0 / sim_hz

    t = 0.0
    for step in range(n):
        t += dt
        sensor = read_sensors(model, data, fsm, t)
        fsm.step(sensor)
        vx, vy, vyaw = decide_command(fsm.state, sensor)
        ctrl.command(vx, vy, vyaw, dt)
        ctrl.write_to(data)
        ctrl.apply_stand_pose(data)
        # Kinematic mode: forward kinematics only, no dynamics integration.
        # This is the same approach used in the starter demos (run_aegis_demo.py).
        # It is "closed-loop" because every step is sensor-driven; it is
        # "kinematic" because we directly set joint angles rather than
        # solving the equations of motion.
        mujoco.mj_forward(model, data)

    if not args.quiet:
        print(f"final state: {fsm.state.value}")
        print(f"transitions: {len(fsm.transitions)}")
        for frm, to, t, reason in fsm.transitions:
            print(f"  t={t:5.2f}  {frm.value} -> {to.value}  ({reason})")
        if fsm.report_time is not None:
            print(f"REPORT reached at t={fsm.report_time:.2f} s")

    return 0 if fsm.state.value == "REPORT" else 1


if __name__ == "__main__":
    sys.exit(main())

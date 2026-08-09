#!/usr/bin/env python3
"""Keyboard teleoperation for the BinBot cell.

The operator jogs the tool in Cartesian space; the same damped-least-squares IK
used by the autonomous policy converts the jog into joint targets, so the human
and the robot share one control stack.

Controls
--------
    W / S      jog +X / -X        (away from / towards the base)
    A / D      jog +Y / -Y        (left / right)
    Q / E      jog +Z / -Z        (up / down)
    Z / C      spin the wrist     (yaw about the tool axis)
    SPACE      toggle the gripper (open / close)
    H          return to the home posture
    R          reset the episode with a new random layout
    P          print the current pose, tactile forces and score

Run with:
    python scripts/teleop.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402

from binbot import BinBotEnv, DiffIK, EnvConfig  # noqa: E402
from binbot.env import HOME_QPOS  # noqa: E402

LINEAR_STEP = 0.012
YAW_STEP = 0.06
WORKSPACE = np.array([[0.10, 0.62], [-0.44, 0.44], [0.42, 0.78]])


class TeleopSession:
    """Holds the mutable teleoperation target and reacts to key presses."""

    def __init__(self, env: BinBotEnv) -> None:
        self.env = env
        self.target_pos = env.ee_pose()[0].copy()
        self.yaw = 0.0
        self.gripper_closed = False
        self.go_home = False

    # ---------------------------------------------------------------- keyboard
    def on_key(self, keycode: int) -> None:
        try:
            key = chr(keycode).upper()
        except ValueError:  # pragma: no cover - non-printable keys
            return

        if key == "W":
            self.target_pos[0] += LINEAR_STEP
        elif key == "S":
            self.target_pos[0] -= LINEAR_STEP
        elif key == "A":
            self.target_pos[1] += LINEAR_STEP
        elif key == "D":
            self.target_pos[1] -= LINEAR_STEP
        elif key == "Q":
            self.target_pos[2] += LINEAR_STEP
        elif key == "E":
            self.target_pos[2] -= LINEAR_STEP
        elif key == "Z":
            self.yaw += YAW_STEP
        elif key == "C":
            self.yaw -= YAW_STEP
        elif key == " ":
            self.gripper_closed = not self.gripper_closed
            if self.gripper_closed:
                self.env.gripper.close()
            else:
                self.env.gripper.open()
        elif key == "H":
            self.go_home = True
        elif key == "R":
            self.env.reset()
            self.target_pos = self.env.ee_pose()[0].copy()
            self.yaw = 0.0
            self.gripper_closed = False
        elif key == "P":
            self.report()

        self.target_pos = np.clip(self.target_pos, WORKSPACE[:, 0], WORKSPACE[:, 1])

    def report(self) -> None:
        pos, _ = self.env.ee_pose()
        forces = self.env.gripper.contact_forces()
        print(
            f"t={self.env.sim_time:6.2f}s  ee=({pos[0]:+.3f} {pos[1]:+.3f} {pos[2]:+.3f})"
            f"  width={self.env.gripper.width:.4f}"
            f"  touch=({forces[0]:.2f} {forces[1]:.2f})"
            f"  sorted={len(self.env.sorted_names)}/{len(self.env.cube_names)}"
        )

    # ------------------------------------------------------------------- loop
    def tick(self) -> None:
        if self.go_home:
            self.env.command_joints(HOME_QPOS)
            if self.env.arm.is_settled(HOME_QPOS, pos_tol=0.05):
                self.go_home = False
                self.target_pos = self.env.ee_pose()[0].copy()
        else:
            self.env.command_pose(self.target_pos, DiffIK.top_down_quat(self.yaw))
        self.env.step()


def main() -> int:
    parser = argparse.ArgumentParser(description="BinBot Sorter teleoperation")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fixed-layout", action="store_true")
    args = parser.parse_args()

    env = BinBotEnv(
        EnvConfig(
            seed=args.seed,
            randomize_layout=not args.fixed_layout,
            max_episode_seconds=float("inf"),
        )
    )
    env.reset(seed=args.seed)

    session = TeleopSession(env)
    print(__doc__)

    with mujoco.viewer.launch_passive(
        env.model, env.data, key_callback=session.on_key
    ) as viewer:
        while viewer.is_running():
            session.tick()
            viewer.sync()

    session.report()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


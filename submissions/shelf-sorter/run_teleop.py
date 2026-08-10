"""Interactive keyboard teleoperation for the ShelfSorter cell.

The operator drives the tool centre point in Cartesian space; the same damped
least-squares IK used by the autonomous planner converts that into joint
targets, so manual and autonomous control share one control stack. Press TAB at
any time to hand over to the planner and watch it finish the job.

Controls
--------
    W / S      move tool along +X / -X
    A / D      move tool along +Y / -Y
    R / F      move tool up / down
    Q / E      rotate tool yaw
    SPACE      toggle gripper open / closed
    TAB        toggle autonomous sorting
    BACKSPACE  reset the episode
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shelf_sorter import (  # noqa: E402
    DifferentialIK,
    EnvConfig,
    IKConfig,
    PlannerConfig,
    ShelfSorterEnv,
    SortingPlanner,
)
from shelf_sorter.env import (  # noqa: E402
    ARM_JOINTS,
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    downward_quat,
)

KEY_TAB = 258
KEY_BACKSPACE = 259
KEY_SPACE = 32

WORKSPACE_MIN = np.array([0.02, -0.42, 0.415])
WORKSPACE_MAX = np.array([0.56, 0.42, 0.90])


class TeleopController:
    """Cartesian jog controller with an autonomous fallback."""

    def __init__(self, env: ShelfSorterEnv, ik: DifferentialIK, step_size: float, yaw_step: float):
        self.env = env
        self.ik = ik
        self.step_size = step_size
        self.yaw_step = yaw_step

        self.target = env.ee_pos.copy()
        self.yaw = 0.0
        self.gripper = GRIPPER_OPEN
        self.autonomous = False
        self.planner = SortingPlanner(env, ik, PlannerConfig())
        self._seed = env.arm_qpos.copy()

    # ------------------------------------------------------------- keyboard

    def on_key(self, keycode: int) -> None:
        key = chr(keycode) if 0 <= keycode < 0x110000 else ""

        if keycode == KEY_TAB:
            self.autonomous = not self.autonomous
            print("autonomous mode: " + ("on" if self.autonomous else "off"))
            return
        if keycode == KEY_BACKSPACE:
            self.reset()
            return
        if keycode == KEY_SPACE:
            self.gripper = GRIPPER_CLOSED if self.gripper > GRIPPER_CLOSED else GRIPPER_OPEN
            return

        delta = np.zeros(3)
        if key in ("W", "w"):
            delta[0] = self.step_size
        elif key in ("S", "s"):
            delta[0] = -self.step_size
        elif key in ("A", "a"):
            delta[1] = self.step_size
        elif key in ("D", "d"):
            delta[1] = -self.step_size
        elif key in ("R", "r"):
            delta[2] = self.step_size
        elif key in ("F", "f"):
            delta[2] = -self.step_size
        elif key in ("Q", "q"):
            self.yaw += self.yaw_step
        elif key in ("E", "e"):
            self.yaw -= self.yaw_step

        self.target = np.clip(self.target + delta, WORKSPACE_MIN, WORKSPACE_MAX)

    def reset(self) -> None:
        self.env.reset()
        self.target = self.env.ee_pos.copy()
        self.yaw = 0.0
        self.gripper = GRIPPER_OPEN
        self.autonomous = False
        self.planner = SortingPlanner(self.env, self.ik, PlannerConfig())
        self._seed = self.env.arm_qpos.copy()
        print("episode reset")

    # -------------------------------------------------------------- control

    def update(self) -> None:
        if self.autonomous:
            self.planner.step()
            self.target = self.env.ee_pos.copy()
            return

        solution, _ = self.ik.solve(
            self.env.data, self.target, downward_quat(self.yaw), seed=self._seed
        )
        self._seed = solution
        self.env.set_arm_target(solution)
        self.env.set_gripper(self.gripper)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Teleoperate the ShelfSorter arm.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--step", type=float, default=0.01, help="Cartesian jog step in metres")
    parser.add_argument("--yaw-step", type=float, default=0.08, help="yaw jog step in radians")
    parser.add_argument("--no-randomise", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    env = ShelfSorterEnv(EnvConfig(seed=args.seed, randomise_layout=not args.no_randomise))
    ik = DifferentialIK(env.model, "ee_site", ARM_JOINTS, IKConfig())
    controller = TeleopController(env, ik, args.step, args.yaw_step)

    print(__doc__)

    with mujoco.viewer.launch_passive(
        env.model, env.data, key_callback=controller.on_key
    ) as viewer:
        while viewer.is_running():
            loop_start = time.perf_counter()
            controller.update()
            env.step()
            viewer.sync()

            remaining = env.control_dt - (time.perf_counter() - loop_start)
            if remaining > 0:
                time.sleep(remaining)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

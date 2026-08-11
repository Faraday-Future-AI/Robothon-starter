"""Keyboard teleoperation of the Tidy-Arm inside the interactive MuJoCo viewer.

Controls
--------
    W / S    move the tool along +x / -x
    A / D    move the tool along +y / -y
    R / F    move the tool up / down
    Q / E    rotate the jaws around the vertical axis
    SPACE    toggle the gripper (open <-> closed)
    G        hand over to the autonomous controller for the nearest parcel
    H        return to the home pose
    X        reset the cell with a fresh random parcel layout
    L        print the current end-effector pose

The operator only edits a Cartesian target; the same damped-least-squares IK
solver and the same position actuators as in the autonomous demo turn it into
joint commands, so teleoperation and autonomy share one control path.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import List

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kinematics import top_down_orientation  # noqa: E402
from task import TidyTask  # noqa: E402
from tidy_env import (DEFAULT_JOBS, GRIPPER_CLOSED, GRIPPER_OPEN, HOME_POSITION,  # noqa: E402
                      HOME_YAW, TidyEnv)

LINEAR_STEP = 0.012          # metres per key press
YAW_STEP = 0.12              # radians per key press
WORKSPACE = ((0.10, 0.60), (-0.46, 0.46), (0.05, 0.55))
KEY_SPACE = 32


class Teleoperator:
    """Turns key presses into Cartesian setpoints for the IK tracker."""

    def __init__(self, env: TidyEnv) -> None:
        self.env = env
        self.target = env.ee_position()
        self.yaw = HOME_YAW
        self.grip = GRIPPER_OPEN
        self.autopilot = False
        self._lock = threading.Lock()
        self._queue: List[int] = []

    # the viewer calls this from its own thread, so only buffer the key here
    def on_key(self, keycode: int) -> None:
        with self._lock:
            self._queue.append(int(keycode))

    def _drain(self) -> List[int]:
        with self._lock:
            keys, self._queue = self._queue, []
        return keys

    @staticmethod
    def _clip(position: np.ndarray) -> np.ndarray:
        return np.array([float(np.clip(position[i], WORKSPACE[i][0], WORKSPACE[i][1]))
                         for i in range(3)])

    def nearest_job(self):
        """The still-unsorted parcel closest to the current tool position."""
        pending = [job for job in DEFAULT_JOBS if not self.env.parcel_in_bin(job)]
        if not pending:
            return None
        tool = self.env.ee_position()
        return min(pending, key=lambda job: float(np.linalg.norm(self.env.body_position(job.parcel) - tool)))

    def process_keys(self) -> None:
        for key in self._drain():
            char = chr(key).upper() if 32 <= key < 127 else ""
            if key == KEY_SPACE:
                self.grip = GRIPPER_CLOSED if self.grip > 0.5 * GRIPPER_OPEN else GRIPPER_OPEN
            elif char == "W":
                self.target = self._clip(self.target + np.array([LINEAR_STEP, 0.0, 0.0]))
            elif char == "S":
                self.target = self._clip(self.target - np.array([LINEAR_STEP, 0.0, 0.0]))
            elif char == "A":
                self.target = self._clip(self.target + np.array([0.0, LINEAR_STEP, 0.0]))
            elif char == "D":
                self.target = self._clip(self.target - np.array([0.0, LINEAR_STEP, 0.0]))
            elif char == "R":
                self.target = self._clip(self.target + np.array([0.0, 0.0, LINEAR_STEP]))
            elif char == "F":
                self.target = self._clip(self.target - np.array([0.0, 0.0, LINEAR_STEP]))
            elif char == "Q":
                self.yaw += YAW_STEP
            elif char == "E":
                self.yaw -= YAW_STEP
            elif char == "H":
                self.target = HOME_POSITION.copy()
                self.yaw = HOME_YAW
            elif char == "X":
                self.env.reset(randomize=True)
                self.target = self.env.ee_position()
                self.yaw = HOME_YAW
                self.grip = GRIPPER_OPEN
            elif char == "L":
                position = self.env.ee_position()
                print("[teleop] tool at [{:.3f} {:.3f} {:.3f}]  yaw {:.3f}  jaws {:.3f}".format(
                    position[0], position[1], position[2], self.yaw, self.grip))
            elif char == "G":
                self.autopilot = True

    def run_autopilot(self) -> None:
        """Let the autonomous state machine finish one parcel, then hand back."""
        self.autopilot = False
        job = self.nearest_job()
        if job is None:
            print("[teleop] nothing left to sort")
            return
        print("[teleop] autopilot: sorting the " + job.label + " parcel")
        TidyTask(self.env, jobs=(job,), verbose=True).sort_parcel(job)
        self.target = self.env.ee_position()
        self.grip = self.env.grip_cmd


def main() -> int:
    env = TidyEnv(control_hz=50.0, log_trajectory=False)
    teleop = Teleoperator(env)
    print(__doc__)

    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=teleop.on_key) as viewer:
        # keep the viewer alive while the autonomous primitives are running
        plain_apply = env.apply_control

        def apply_and_sync(q_target=None, grip_target=None):
            plain_apply(q_target, grip_target)
            viewer.sync()

        env.apply_control = apply_and_sync
        while viewer.is_running():
            teleop.process_keys()
            if teleop.autopilot:
                teleop.run_autopilot()
                continue
            q_target, _, _ = env.kin.solve(env.q_cmd, teleop.target, top_down_orientation(teleop.yaw))
            env.apply_control(q_target, teleop.grip)
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

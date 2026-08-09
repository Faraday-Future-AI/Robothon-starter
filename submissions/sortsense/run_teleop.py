#!/usr/bin/env python3
"""Interactive Cartesian teleoperation of the SortSense cell.

    python run_teleop.py

Opens the native MuJoCo viewer.  The keyboard drives a Cartesian target that is
converted to joint commands by the same damped least-squares IK the autonomous
controller uses, so teleoperation and autonomy share one control stack.

    W / S      move the tool along +x / -x
    A / D      move the tool along +y / -y
    Q / E      move the tool up / down
    Z / C      rotate the jaws about the world z axis
    SPACE      toggle the gripper (open <-> grasp)
    G          run one automatic weighing of whatever is being held
    H          return to the home posture
    X          reset the scene (new random hidden masses)
    P          print the current state to the terminal
    ESC        quit (viewer window shortcut)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from sortsense import SortSenseCell, tool_down_quat

HERE = Path(__file__).resolve().parent

WORKSPACE_MIN = np.array([-0.10, -0.45, 0.415])
WORKSPACE_MAX = np.array([0.55, 0.45, 0.85])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SortSense keyboard teleoperation")
    parser.add_argument("--model", default=str(HERE / "scene.xml"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--randomize", action="store_true",
                        help="start with random hidden masses and parcel jitter")
    parser.add_argument("--step", type=float, default=0.012,
                        help="Cartesian jog increment in metres")
    parser.add_argument("--yaw-step", type=float, default=0.10,
                        help="jaw rotation increment in radians")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    cell = SortSenseCell(args.model, seed=args.seed)
    cell.reset(randomize=args.randomize, seed=args.seed)
    cell.set_gripper_ctrl(cell.GRIPPER_OPEN)

    target = cell.tcp_pos.astype(float).copy()
    state = {"yaw": cell.GRASP_YAW, "grip": cell.GRIPPER_OPEN, "tare": None}
    print(__doc__)

    def jog(axis: int, sign: float) -> None:
        target[axis] = float(np.clip(target[axis] + sign * args.step,
                                     WORKSPACE_MIN[axis], WORKSPACE_MAX[axis]))

    def weigh() -> None:
        if state["tare"] is None:
            print("[info] no tare yet: hold nothing, press G once to tare, "
                  "then grasp a parcel and press G again")
            state["tare"] = float(np.linalg.norm(cell.sensor("wrist_force")))
            print(f"[info] tare = {state['tare']:.4f} N")
            return
        loaded = float(np.linalg.norm(cell.sensor("wrist_force")))
        mass = max(0.0, (loaded - state["tare"]) / cell.gravity)
        verdict = "HEAVY" if mass >= 0.20 else "LIGHT"
        print(f"[weigh] {loaded:.4f} N -> {mass * 1000:.0f} g -> {verdict}")

    def on_key(keycode: int) -> None:
        try:
            key = chr(keycode).upper()
        except ValueError:
            return
        if key == "W":
            jog(0, +1.0)
        elif key == "S":
            jog(0, -1.0)
        elif key == "A":
            jog(1, +1.0)
        elif key == "D":
            jog(1, -1.0)
        elif key == "Q":
            jog(2, +1.0)
        elif key == "E":
            jog(2, -1.0)
        elif key == "Z":
            state["yaw"] += args.yaw_step
        elif key == "C":
            state["yaw"] -= args.yaw_step
        elif key == " ":
            state["grip"] = (cell.GRIPPER_GRASP
                             if state["grip"] > cell.GRIPPER_GRASP + 1e-4
                             else cell.GRIPPER_OPEN)
        elif key == "G":
            weigh()
        elif key == "H":
            cell.move_joint(np.asarray(cell.HOME_QPOS, dtype=float), 1.2)
            target[:] = cell.tcp_pos
        elif key == "X":
            cell.reset(randomize=True)
            cell.set_gripper_ctrl(cell.GRIPPER_OPEN)
            state["grip"] = cell.GRIPPER_OPEN
            state["tare"] = None
            target[:] = cell.tcp_pos
            print("[info] scene reset with new hidden masses")
        elif key == "P":
            left, right = cell.touch
            print(f"[state] tcp {np.round(cell.tcp_pos, 4).tolist()}  "
                  f"jaw gap {cell.gripper_width * 2000:.1f} mm  "
                  f"touch {left:.2f}/{right:.2f} N  "
                  f"|F| {np.linalg.norm(cell.sensor('wrist_force')):.3f} N  "
                  f"range {cell.sensor('palm_range')[0]:.3f} m")

    steps_per_frame = max(1, int(round(1.0 / (60.0 * cell.dt))))
    with mujoco.viewer.launch_passive(cell.model, cell.data,
                                      key_callback=on_key) as viewer:
        viewer.cam.azimuth = 140.0
        viewer.cam.elevation = -22.0
        viewer.cam.distance = 1.9
        viewer.cam.lookat[:] = np.array([0.15, 0.0, 0.45])
        while viewer.is_running():
            frame_start = time.perf_counter()
            solution = cell.ik.solve(target, tool_down_quat(state["yaw"]), cell.arm_qpos)
            cell.set_arm_ctrl(solution.qpos)
            cell.set_gripper_ctrl(state["grip"])
            cell.step(steps_per_frame)
            viewer.sync()
            sleep = steps_per_frame * cell.dt - (time.perf_counter() - frame_start)
            if sleep > 0.0:
                time.sleep(sleep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Keyboard teleoperation for Sortify-Bench.

A Cartesian target is moved by key presses and tracked with the same
differential-IK controller used by the autonomous demo, so an operator can
hand-collect demonstrations in the very same scene.

    python teleop.py                 # drive the arm by hand
    python teleop.py --record data/teleop.npz

Controls (focus the viewer window)
    W / S   move target +X / -X          A / D   move target +Y / -Y
    Q / E   move target +Z / -Z          Z / C   rotate wrist yaw
    space   toggle the gripper           R       reset to the home pose
    P       print the current target      esc    quit (viewer shortcut)
"""

from __future__ import annotations

import argparse
import os
import time

import mujoco
import mujoco.viewer
import numpy as np

from ik import DiffIK, IKSettings
from run_demo import ARM_JOINTS, HOME_Q, JAW_CLOSE, JAW_OPEN, SCENE, sensor

STEP_XY = 0.01      # metres per key press
STEP_Z = 0.01
STEP_YAW = 0.15     # radians per key press
HOME_TARGET = np.array([0.45, 0.0, 0.55])


class Teleop:
    def __init__(self, model, data, record=""):
        self.model = model
        self.data = data
        self.ik = DiffIK(model, "pinch", ARM_JOINTS, IKSettings())
        self.target = HOME_TARGET.copy()
        self.yaw = 0.0
        self.jaw = JAW_OPEN
        self.record = record
        self.log = []
        self.pinch = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pinch")
        self.reset()

    def reset(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.ctrl[:6] = HOME_Q
        self.data.ctrl[6:8] = JAW_OPEN
        self.jaw = JAW_OPEN
        self.yaw = 0.0
        self.target = HOME_TARGET.copy()
        mujoco.mj_forward(self.model, self.data)

    def on_key(self, keycode):
        key = chr(keycode).lower() if 0 < keycode < 0x110000 else ""
        if key == "w":
            self.target[0] += STEP_XY
        elif key == "s":
            self.target[0] -= STEP_XY
        elif key == "a":
            self.target[1] += STEP_XY
        elif key == "d":
            self.target[1] -= STEP_XY
        elif key == "q":
            self.target[2] += STEP_Z
        elif key == "e":
            self.target[2] -= STEP_Z
        elif key == "z":
            self.yaw += STEP_YAW
        elif key == "c":
            self.yaw -= STEP_YAW
        elif key == " ":
            self.jaw = JAW_CLOSE if self.jaw == JAW_OPEN else JAW_OPEN
        elif key == "r":
            self.reset()
        elif key == "p":
            print("target = %.3f %.3f %.3f  yaw = %.2f  jaw = %.3f"
                  % (self.target[0], self.target[1], self.target[2], self.yaw, self.jaw))
        self.target[2] = float(np.clip(self.target[2], 0.41, 0.95))

    def control(self):
        q_goal, _ = self.ik.solve(self.data, self.target, DiffIK.top_down_quat(self.yaw),
                                  q_seed=self.data.ctrl[:6].copy())
        # first-order filter keeps the commanded joints smooth under fast key taps
        self.data.ctrl[:6] += 0.08 * (q_goal - self.data.ctrl[:6])
        self.data.ctrl[6:8] = self.jaw
        if self.record:
            self.log.append(np.concatenate((
                [self.data.time], self.data.qpos[:8].copy(), self.data.ctrl.copy(),
                self.data.site_xpos[self.pinch].copy(),
                [sensor(self.model, self.data, "pad_left_touch"),
                 sensor(self.model, self.data, "pad_right_touch")],
            )))

    def save(self):
        if not self.record or not self.log:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.record)), exist_ok=True)
        np.savez_compressed(self.record, teleop=np.asarray(self.log))
        print("[ok] wrote %s (%d samples)" % (self.record, len(self.log)))


def main():
    parser = argparse.ArgumentParser(description="Sortify-Bench keyboard teleoperation")
    parser.add_argument("--record", default="", help="save the teleop trace to this .npz")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(SCENE)
    data = mujoco.MjData(model)
    teleop = Teleop(model, data, args.record)

    print(__doc__)
    with mujoco.viewer.launch_passive(model, data, key_callback=teleop.on_key) as viewer:
        wall = time.perf_counter()
        while viewer.is_running():
            teleop.control()
            mujoco.mj_step(model, data)
            viewer.sync()
            lag = data.time - (time.perf_counter() - wall)
            if lag > 0:
                time.sleep(lag)
    teleop.save()


if __name__ == "__main__":
    main()

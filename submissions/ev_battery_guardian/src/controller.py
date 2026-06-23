import json
from pathlib import Path

import mujoco
import numpy as np


def min_jerk(t, t0, tf, q0, qf):
    q0 = np.asarray(q0, dtype=float)
    qf = np.asarray(qf, dtype=float)
    if t <= t0:
        return q0.copy()
    if t >= tf or tf <= t0:
        return qf.copy()
    tau = (t - t0) / (tf - t0)
    blend = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
    return q0 + (qf - q0) * blend


def _name_id(model, object_type, name):
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise ValueError(f"Missing MuJoCo name: {name}")
    return object_id


class Controller:
    def __init__(self, model, data, config_path="configs/controller_config.json"):
        self.model = model
        self.data = data
        self.config = json.loads(Path(config_path).read_text(encoding="utf-8"))

        self.actuator_ids = [
            _name_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in ("act_x", "act_y", "act_z")
        ]
        self.gripper_actuator_ids = [
            _name_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in ("act_grip_left", "act_grip_right")
        ]
        self.joint_ids = [
            _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in ("x_joint", "y_joint", "z_joint")
        ]
        self.gripper_joint_ids = [
            _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in ("gripper_joint_left", "gripper_joint_right")
        ]
        self.tip_site_id = _name_id(model, mujoco.mjtObj.mjOBJ_SITE, "grip_site")

        self.start_pos = self.get_pos()
        self.target_pos = self.start_pos.copy()
        self.t0 = 0.0
        self.tf = 0.0
        self.gripper_target = float(self.config["gripper_open"])

    def get_pos(self):
        return np.array(
            [self.data.qpos[self.model.jnt_qposadr[joint_id]] for joint_id in self.joint_ids],
            dtype=float,
        )

    def get_velocity(self):
        return np.array(
            [self.data.qvel[self.model.jnt_dofadr[joint_id]] for joint_id in self.joint_ids],
            dtype=float,
        )

    def get_tip_pos(self):
        return self.data.site_xpos[self.tip_site_id].copy()

    def get_gripper_qpos(self):
        return np.array(
            [self.data.qpos[self.model.jnt_qposadr[joint_id]] for joint_id in self.gripper_joint_ids],
            dtype=float,
        )

    def move_to(self, qpos_target, duration, current_time):
        lower = np.asarray(self.config["xyz_min"], dtype=float)
        upper = np.asarray(self.config["xyz_max"], dtype=float)
        self.start_pos = self.get_pos()
        self.target_pos = np.clip(np.asarray(qpos_target, dtype=float), lower, upper)
        self.t0 = float(current_time)
        self.tf = float(current_time + max(duration, 0.0))

    def move_tip_to(self, world_xyz, duration, current_time, z_offset):
        target = np.asarray(world_xyz, dtype=float).copy()
        target[2] -= float(z_offset)
        self.move_to(target, duration, current_time)

    def set_gripper(self, g):
        self.gripper_target = float(
            np.clip(g, self.config["gripper_min"], self.config["gripper_max"])
        )

    def is_done(self, current_time):
        if current_time < self.tf:
            return False
        position_ok = np.linalg.norm(self.get_pos() - self.target_pos) <= self.config["position_tolerance"]
        velocity_ok = np.linalg.norm(self.get_velocity()) <= self.config["velocity_tolerance"]
        return bool(position_ok and velocity_ok)

    def step(self, current_time):
        command = min_jerk(current_time, self.t0, self.tf, self.start_pos, self.target_pos)
        for index, actuator_id in enumerate(self.actuator_ids):
            self.data.ctrl[actuator_id] = command[index]
        for actuator_id in self.gripper_actuator_ids:
            self.data.ctrl[actuator_id] = self.gripper_target


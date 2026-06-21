import numpy as np
import mujoco
import json

def min_jerk(t, t0, tf, q0, qf):
    if t < t0: return q0
    if t > tf: return qf
    if tf == t0: return qf
    tau = (t - t0) / (tf - t0)
    return q0 + (qf - q0) * (10 * tau**3 - 15 * tau**4 + 6 * tau**5)

class Controller:
    def __init__(self, model, data, config_path="configs/controller_config.json"):
        self.model = model
        self.data = data
        with open(config_path, "r") as f:
            self.config = json.load(f)
            
        self.x_act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'act_x')
        self.y_act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'act_y')
        self.z_act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'act_z')
        self.g1_act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'act_grip1')
        self.g2_act = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'act_grip2')

        self.x_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'x_joint')
        self.y_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'y_joint')
        self.z_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, 'z_joint')

        self.target_pos = np.zeros(3)
        self.start_pos = np.zeros(3)
        self.gripper_target = 0.02 # open by default
        self.t0 = 0.0
        self.tf = 0.0

    def move_to(self, pos, duration, current_time):
        self.start_pos = self.get_pos()
        self.target_pos = np.array(pos)
        self.t0 = current_time
        self.tf = current_time + duration

    def set_gripper(self, width):
        # width is the total distance between fingers, each finger moves width/2
        self.gripper_target = width / 2.0

    def get_pos(self):
        return np.array([
            self.data.qpos[self.model.jnt_qposadr[self.x_joint]],
            self.data.qpos[self.model.jnt_qposadr[self.y_joint]],
            self.data.qpos[self.model.jnt_qposadr[self.z_joint]]
        ])

    def is_done(self, current_time):
        if current_time < self.tf:
            return False
        dist = np.linalg.norm(self.get_pos() - self.target_pos)
        return dist < self.config['position_tolerance']

    def step(self, current_time):
        cmd = np.zeros(3)
        for i in range(3):
            cmd[i] = min_jerk(current_time, self.t0, self.tf, self.start_pos[i], self.target_pos[i])
        
        cmd[0] = np.clip(cmd[0], -0.5, 0.5)
        cmd[1] = np.clip(cmd[1], -0.5, 0.5)
        cmd[2] = np.clip(cmd[2], -0.5, 0.2)
        gripper_cmd = np.clip(self.gripper_target, 0.0, 0.02)

        self.data.ctrl[self.x_act] = cmd[0]
        self.data.ctrl[self.y_act] = cmd[1]
        self.data.ctrl[self.z_act] = cmd[2]
        self.data.ctrl[self.g1_act] = gripper_cmd
        self.data.ctrl[self.g2_act] = gripper_cmd

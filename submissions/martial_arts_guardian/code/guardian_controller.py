import numpy as np
import mujoco
import os


class GuardianController:
    def __init__(self, model_path):
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        
        self.joint_names = [
            'neck_yaw', 'neck_pitch',
            'right_shoulder_yaw', 'right_shoulder_pitch', 'right_shoulder_roll',
            'right_elbow', 'right_wrist_yaw', 'right_wrist_pitch',
            'left_shoulder_yaw', 'left_shoulder_pitch', 'left_shoulder_roll',
            'left_elbow', 'left_wrist_yaw', 'left_wrist_pitch',
            'right_hip_yaw', 'right_hip_pitch', 'right_hip_roll',
            'right_knee', 'right_ankle_pitch', 'right_ankle_roll',
            'left_hip_yaw', 'left_hip_pitch', 'left_hip_roll',
            'left_knee', 'left_ankle_pitch', 'left_ankle_roll'
        ]
        
        self.joint_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in self.joint_names]
        self.actuator_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in self.joint_names]
        
        self.current_action = 'idle'
        self.action_time = 0
        self.phase = 0
        
        self.home_positions = np.zeros(len(self.joint_names))
        
        self.punch_trajectory = self._generate_punch_trajectory()
        self.block_trajectory = self._generate_block_trajectory()
        self.kick_trajectory = self._generate_kick_trajectory()
        
        self.threat_detected = False
        self.threat_position = np.array([1.5, 0, 1.0])
        self.target_position = np.array([0.0, 1.0, 1.0])
        
        # 目标和威胁物体的状态
        self.target_hit = False
        self.threat_moved = False
    
    def _generate_punch_trajectory(self):
        trajectory = []
        steps = 80
        for i in range(steps):
            t = i / (steps - 1)
            pos = np.copy(self.home_positions)
            
            # 快速有力的右拳攻击 - 目标在正前方偏右
            punch_t = np.power(t, 0.6)  # 快速加速
            pos[2] = np.radians(100 * np.sin(punch_t * np.pi))  # 右肩摆动
            pos[3] = np.radians(-200 * punch_t)  # 向前伸展
            pos[4] = np.radians(90 * punch_t)  # 旋转
            pos[5] = np.radians(200 * (1 - punch_t))  # 肘部伸展
            
            trajectory.append(pos)
        return trajectory
    
    def _generate_block_trajectory(self):
        trajectory = []
        steps = 70
        for i in range(steps):
            t = i / (steps - 1)
            pos = np.copy(self.home_positions)
            
            # 快速的左臂格挡 - 向左前方格挡
            block_t = np.power(t, 0.5)
            pos[9] = np.radians(-180 * block_t)  # 左肩抬起
            pos[10] = np.radians(-150 * block_t)  # 左臂向前
            pos[11] = np.radians(220 * block_t)  # 肘部弯曲
            
            trajectory.append(pos)
        return trajectory
    
    def _generate_kick_trajectory(self):
        trajectory = []
        steps = 100
        for i in range(steps):
            t = i / (steps - 1)
            pos = np.copy(self.home_positions)
            
            # 强力的右腿踢击 - 向右侧踢
            kick_t = np.power(t, 0.55)
            pos[15] = np.radians(-220 * np.sin(kick_t * np.pi))  # 髋部摆动
            pos[17] = np.radians(260 * np.sin(kick_t * np.pi))  # 膝盖伸展
            
            trajectory.append(pos)
        return trajectory
    
    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.current_action = 'idle'
        self.action_time = 0
        self.phase = 0
        self.threat_detected = False
        self.target_hit = False
        self.threat_moved = False
    
    def step(self, action=None):
        if action is not None:
            self.current_action = action
            self.action_time = 0
            self.phase = 0
        
        ctrl = np.copy(self.home_positions)
        
        if self.current_action == 'right_punch':
            if self.phase < len(self.punch_trajectory):
                ctrl = self.punch_trajectory[self.phase]
                self.phase += 1
            else:
                ctrl = self.punch_trajectory[-1]
        
        elif self.current_action == 'left_block':
            if self.phase < len(self.block_trajectory):
                ctrl = self.block_trajectory[self.phase]
                self.phase += 1
            else:
                ctrl = self.block_trajectory[-1]
        
        elif self.current_action == 'right_kick':
            if self.phase < len(self.kick_trajectory):
                ctrl = self.kick_trajectory[self.phase]
                self.phase += 1
            else:
                ctrl = self.kick_trajectory[-1]
        
        elif self.current_action == 'combo':
            combo_phase = self.phase // 80  # 每个动作更多时间
            if combo_phase == 0:
                if self.phase % 80 < len(self.punch_trajectory):
                    idx = min(self.phase % 80, len(self.punch_trajectory)-1)
                    ctrl = self.punch_trajectory[idx]
                else:
                    ctrl = self.punch_trajectory[-1]
            elif combo_phase == 1:
                local_phase = self.phase - 80
                if local_phase < len(self.block_trajectory):
                    idx = min(local_phase, len(self.block_trajectory)-1)
                    ctrl = self.block_trajectory[idx]
                else:
                    ctrl = self.block_trajectory[-1]
            elif combo_phase == 2:
                local_phase = self.phase - 160
                if local_phase < len(self.kick_trajectory):
                    idx = min(local_phase, len(self.kick_trajectory)-1)
                    ctrl = self.kick_trajectory[idx]
                else:
                    ctrl = self.kick_trajectory[-1]
            self.phase += 1
        
        elif self.current_action == 'defend':
            ctrl[9] = np.radians(-140)
            ctrl[10] = np.radians(-160)
            ctrl[11] = np.radians(200)
            ctrl[2] = np.radians(120)
            ctrl[3] = np.radians(-130)
        
        self.data.ctrl[self.actuator_ids] = ctrl
        
        mujoco.mj_step(self.model, self.data)
        self.action_time += 1
        
        return self._get_observation()
    
    def _get_observation(self):
        obs = {
            'joint_positions': self.data.qpos[:len(self.joint_names)].copy(),
            'joint_velocities': self.data.qvel[:len(self.joint_names)].copy(),
            'torso_position': np.array([0, 0, 0.8]),
            'torso_orientation': np.array([1, 0, 0, 0]),
            'torso_linvel': np.zeros(3),
            'torso_angvel': np.zeros(3)
        }
        return obs
    
    def detect_threat(self):
        torso_pos = np.array([0, 0, 0.8])
        distance = np.linalg.norm(self.threat_position - torso_pos)
        self.threat_detected = distance < 2.0
        return self.threat_detected
    
    def set_threat_position(self, pos):
        self.threat_position = pos.copy()
    
    def set_target_position(self, pos):
        self.target_position = pos.copy()
    
    def get_sensor_data(self):
        sensors = {}
        for i in range(self.model.nsensor):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, i)
            if name:
                adr = self.model.sensor_adr[i]
                dim = self.model.sensor_dim[i]
                sensors[name] = self.data.sensordata[adr:adr+dim].copy()
        return sensors
    
    def balance_control(self):
        correction = np.zeros(len(self.joint_names))
        return correction

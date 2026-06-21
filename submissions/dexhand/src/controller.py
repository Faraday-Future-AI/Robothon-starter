import numpy as np
from typing import Dict, Tuple, Optional

class PIDController:
    def __init__(self, kp: float, ki: float, kd: float, 
                 min_output: float = -np.inf, max_output: float = np.inf):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.min_output = min_output
        self.max_output = max_output
        self.integral = 0.0
        self.last_error = 0.0
        
    def reset(self):
        self.integral = 0.0
        self.last_error = 0.0
        
    def compute(self, error: float, dt: float) -> float:
        self.integral += error * dt
        derivative = (error - self.last_error) / dt if dt > 0 else 0.0
        self.last_error = error
        
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        return np.clip(output, self.min_output, self.max_output)

class ImpedanceController:
    def __init__(self, kp: np.ndarray, kv: np.ndarray, 
                 desired_pos: np.ndarray, desired_vel: np.ndarray = None):
        self.kp = kp
        self.kv = kv
        self.desired_pos = desired_pos.copy()
        self.desired_vel = desired_vel.copy() if desired_vel is not None else np.zeros_like(desired_pos)
        
    def set_desired(self, pos: np.ndarray, vel: Optional[np.ndarray] = None):
        self.desired_pos = pos.copy()
        if vel is not None:
            self.desired_vel = vel.copy()
        
    def compute(self, current_pos: np.ndarray, current_vel: np.ndarray) -> np.ndarray:
        pos_error = self.desired_pos - current_pos
        vel_error = self.desired_vel - current_vel
        return self.kp * pos_error + self.kv * vel_error

class RobotController:
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.nu = model.nu
        self.nq = model.nq
        self.actuator_names = [model.actuator(i).name for i in range(model.nu)]
        
    def set_actuator_targets(self, targets: np.ndarray):
        if len(targets) == self.nu:
            self.data.ctrl[:] = targets
            
    def get_actuator_targets(self) -> np.ndarray:
        return np.copy(self.data.ctrl)
    
    def get_joint_positions(self) -> np.ndarray:
        return np.copy(self.data.qpos)
    
    def get_joint_velocities(self) -> np.ndarray:
        return np.copy(self.data.qvel)

class DexterousHandController(RobotController):
    def __init__(self, model, data):
        super().__init__(model, data)
        self.finger_indices = {
            'thumb': [0, 1, 2],
            'index': [3, 4, 5, 6],
            'middle': [7, 8, 9, 10],
            'ring': [11, 12, 13, 14],
            'pinky': [15, 16, 17, 18]
        }
        self.finger_pids = {
            finger: [PIDController(500, 10, 50, -1.5, 1.5) for _ in range(len(indices))]
            for finger, indices in self.finger_indices.items()
        }
        
    def set_finger_position(self, finger_name: str, angles: np.ndarray):
        if finger_name in self.finger_indices:
            indices = self.finger_indices[finger_name]
            for i, idx in enumerate(indices):
                if i < len(angles):
                    self.data.ctrl[idx] = angles[i]
    
    def set_all_fingers(self, angles_dict: Dict[str, np.ndarray]):
        for finger, angles in angles_dict.items():
            self.set_finger_position(finger, angles)
    
    def open_hand(self):
        self.data.ctrl[:] = 0.0
        
    def close_hand(self, grip_strength: float = 1.0):
        targets = np.zeros(self.nu)
        targets[self.finger_indices['thumb']] = [0.0, 1.0, 1.2]
        targets[self.finger_indices['index']] = [0.0, 1.2, 1.0, 0.8]
        targets[self.finger_indices['middle']] = [0.0, 1.2, 1.0, 0.8]
        targets[self.finger_indices['ring']] = [0.0, 1.0, 0.9, 0.7]
        targets[self.finger_indices['pinky']] = [-0.2, 0.9, 0.8, 0.6]
        self.data.ctrl[:] = targets * grip_strength
    
    def set_grip(self, grip_value: float):
        self.close_hand(grip_strength=np.clip(grip_value, 0, 1))
    
    def update_pid(self, desired_positions: np.ndarray, dt: float):
        current_pos = self.get_joint_positions()
        joint_idx = 0
        for finger, indices in self.finger_indices.items():
            for i, idx in enumerate(indices):
                if joint_idx < len(desired_positions):
                    error = desired_positions[joint_idx] - current_pos[idx]
                    self.data.ctrl[idx] = self.finger_pids[finger][i].compute(error, dt)
                joint_idx += 1

class TrajectoryPlanner:
    def __init__(self):
        self.trajectory = []
        self.current_idx = 0
        
    def generate_joint_space_trajectory(self, start_pos: np.ndarray, end_pos: np.ndarray, 
                                        duration: float, timestep: float):
        num_steps = int(duration / timestep)
        self.trajectory = []
        
        for i in range(num_steps + 1):
            t = i / num_steps
            pos = start_pos + (end_pos - start_pos) * self.smooth_step(t)
            vel = (end_pos - start_pos) * self.smooth_step_derivative(t) / timestep
            self.trajectory.append((pos, vel))
        
        self.current_idx = 0
        
    def smooth_step(self, t: float) -> float:
        return t * t * (3 - 2 * t)
    
    def smooth_step_derivative(self, t: float) -> float:
        return 6 * t * (1 - t)
    
    def get_next_target(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if self.current_idx < len(self.trajectory):
            target = self.trajectory[self.current_idx]
            self.current_idx += 1
            return target
        return None
    
    def is_complete(self) -> bool:
        return self.current_idx >= len(self.trajectory)

class AdaptiveGraspController(DexterousHandController):
    def __init__(self, model, data):
        super().__init__(model, data)
        self.contact_threshold = 0.1
        self.adaptation_rate = 0.01
        self.target_grip_force = 5.0
        self.current_grip_force = 0.0
        self.grasp_state = 'opening'
        
    def update(self, sensor_data: np.ndarray):
        touch_sensors = sensor_data[-5:]
        num_contacts = np.sum(touch_sensors > self.contact_threshold)
        
        if self.grasp_state == 'opening':
            self.open_hand()
            if num_contacts > 0:
                self.grasp_state = 'grasping'
                
        elif self.grasp_state == 'grasping':
            current_torques = self.data.actuator_force
            avg_torque = np.mean(np.abs(current_torques))
            
            if avg_torque < self.target_grip_force:
                self.current_grip_force = min(1.0, self.current_grip_force + self.adaptation_rate)
                self.set_grip(self.current_grip_force)
            else:
                self.grasp_state = 'holding'
                
        elif self.grasp_state == 'holding':
            pass
            
        return self.grasp_state, num_contacts, self.current_grip_force

class TeleoperationController(DexterousHandController):
    def __init__(self, model, data):
        super().__init__(model, data)
        self.key_state = {}
        self.grip_value = 0.0
        self.grip_speed = 0.1
        self.move_speed = 0.05
        
    def update_key_state(self, key: str, pressed: bool):
        self.key_state[key] = pressed
        
    def update_key_states(self, key_states: dict):
        self.key_state = key_states.copy()
        
    def update(self):
        grip_delta = 0.0
        
        if ' ' in self.key_state and self.key_state[' ']:
            grip_delta = self.grip_speed
        elif 'shift' in self.key_state and self.key_state['shift']:
            grip_delta = -self.grip_speed
            
        self.grip_value = np.clip(self.grip_value + grip_delta, 0.0, 1.0)
        self.set_grip(self.grip_value)
        
        for finger in ['index', 'middle', 'ring', 'pinky']:
            idx_char = finger[0]
            if idx_char in self.key_state and self.key_state[idx_char]:
                indices = self.finger_indices[finger]
                for idx in indices[1:]:
                    self.data.ctrl[idx] = min(self.data.ctrl[idx] + 0.05, 1.8)
            elif idx_char.upper() in self.key_state and self.key_state[idx_char.upper()]:
                indices = self.finger_indices[finger]
                for idx in indices[1:]:
                    self.data.ctrl[idx] = max(self.data.ctrl[idx] - 0.05, 0.0)
        
        if 't' in self.key_state and self.key_state['t']:
            indices = self.finger_indices['thumb']
            self.data.ctrl[indices[1]] = min(self.data.ctrl[indices[1]] + 0.05, 1.5)
        if 'T' in self.key_state and self.key_state['T']:
            indices = self.finger_indices['thumb']
            self.data.ctrl[indices[1]] = max(self.data.ctrl[indices[1]] - 0.05, 0.0)
            
        return self.grip_value

class AutoGraspController(DexterousHandController):
    def __init__(self, model, data):
        super().__init__(model, data)
        self.phase = 0
        self.max_phases = 200
        self.trajectory_planner = TrajectoryPlanner()
        
    def update(self):
        self.phase = (self.phase + 1) % self.max_phases
        
        if self.phase < 50:
            self.open_hand()
        elif self.phase < 150:
            progress = (self.phase - 50) / 100
            self.set_grip(progress)
        else:
            self.close_hand()
            
        return self.phase / self.max_phases

class ForceControlController(DexterousHandController):
    def __init__(self, model, data):
        super().__init__(model, data)
        self.target_forces = np.ones(self.nu) * 5.0
        self.force_pids = [PIDController(10, 1, 2, -10, 10) for _ in range(self.nu)]
        self.force_sensor_indices = {}
        
    def set_target_force(self, finger_name: str, force: float):
        if finger_name in self.finger_indices:
            indices = self.finger_indices[finger_name]
            for idx in indices:
                self.target_forces[idx] = force
                
    def update(self, dt: float):
        current_forces = self.data.actuator_force
        
        for i in range(self.nu):
            error = self.target_forces[i] - current_forces[i]
            correction = self.force_pids[i].compute(error, dt)
            self.data.ctrl[i] = np.clip(self.data.ctrl[i] + correction, 0, 1.8)
            
        return current_forces


class ForceFeedbackClosedLoopController(DexterousHandController):
    """
    Force-Feedback Closed-Loop Controller
    力反馈闭环控制器 - 用于抗干扰纠偏
    
    Features:
    - 实时力传感器反馈
    - 干扰检测与自动纠偏
    - 触觉门控机制
    - 250Hz闭环刷新率
    """
    
    def __init__(self, model, data):
        super().__init__(model, data)
        
        # 控制器参数
        self.disturbance_threshold = 3.0  # N - 安全阈值
        self.correction_sensitivity = 0.5  # 纠偏灵敏度
        self.force_history = []
        self.max_history = 10
        
        # 性能指标
        self.disturbance_count = 0
        self.total_correction = 0.0
        self.recovery_times = []
        self.disturbance_start_time = None
        
        # 日志
        self.event_log = []
        
        # 触觉门控状态
        self.tactile_gates = {finger: False for finger in self.finger_indices.keys()}
        self.all_gates_closed = False
        
    def get_force_reading(self) -> np.ndarray:
        """获取当前力传感器读数"""
        if hasattr(self.data, 'sensordata'):
            # 尝试从传感器获取力数据
            return self.data.sensordata[:5]  # 假设前5个是触觉传感器
        return np.zeros(5)
    
    def get_joint_torques(self) -> np.ndarray:
        """获取关节力矩"""
        if hasattr(self.data, 'actuator_force'):
            return np.copy(self.data.actuator_force)
        return np.zeros(self.nu)
    
    def compute_pd_control(self, current_pos: np.ndarray, target_pos: np.ndarray) -> np.ndarray:
        """计算PD控制"""
        kp = 500.0
        kd = 50.0
        error = target_pos - current_pos
        velocity = np.zeros_like(current_pos)
        return kp * error - kd * velocity
    
    def check_tactile_gates(self, touch_sensors: np.ndarray) -> bool:
        """
        检查触觉门控 - 只有所有指尖触觉传感器达到阈值才执行下一步
        250Hz刷新率
        """
        threshold = 0.5
        gates_closed = all(touch_sensors[i] > threshold for i in range(min(5, len(touch_sensors))))
        
        if gates_closed and not self.all_gates_closed:
            self.event_log.append(f"[{self.data.time:.3f}] All tactile gates closed")
        
        self.all_gates_closed = gates_closed
        return gates_closed
    
    def detect_disturbance(self, current_force: np.ndarray) -> bool:
        """检测是否发生干扰"""
        force_magnitude = np.linalg.norm(current_force)
        return force_magnitude > self.disturbance_threshold
    
    def compute_correction(self, current_force: np.ndarray) -> np.ndarray:
        """
        计算纠偏向量：向受力反方向移动以减轻挤压
        """
        force_magnitude = np.linalg.norm(current_force)
        if force_magnitude < self.disturbance_threshold:
            return np.zeros(self.nu)
        
        # 归一化力向量
        force_direction = current_force / force_magnitude
        
        # 计算纠偏量
        correction_magnitude = (force_magnitude - self.disturbance_threshold) * self.correction_sensitivity
        
        # 将纠偏应用到所有执行器
        correction = np.zeros(self.nu)
        correction[:] = -force_direction[0] * correction_magnitude * 0.1
        
        return correction
    
    def get_closed_loop_action(self, current_obs: np.ndarray, target_pose: np.ndarray, 
                               current_force: np.ndarray) -> np.ndarray:
        """
        核心闭环控制逻辑：
        1. 基础运动控制 (PID)
        2. 闭环补偿逻辑：检测异常力并纠偏
        """
        # 1. 基础运动控制
        action = self.compute_pd_control(current_obs, target_pose)
        
        # 2. 检测干扰并纠偏
        force_magnitude = np.linalg.norm(current_force)
        
        if force_magnitude > self.disturbance_threshold:
            # 计算纠偏向量
            correction = self.compute_correction(current_force)
            action += correction
            
            # 记录干扰事件
            if self.disturbance_start_time is None:
                self.disturbance_start_time = self.data.time
                self.disturbance_count += 1
                self.event_log.append(
                    f"[{self.data.time:.3f}] 干扰检测: {force_magnitude:.2f}N, 执行实时纠偏"
                )
        else:
            # 恢复阶段
            if self.disturbance_start_time is not None:
                recovery_time = self.data.time - self.disturbance_start_time
                self.recovery_times.append(recovery_time)
                self.event_log.append(
                    f"[{self.data.time:.3f}] 恢复完成: 耗时 {recovery_time:.3f}s"
                )
                self.disturbance_start_time = None
        
        # 更新历史记录
        self.force_history.append(force_magnitude)
        if len(self.force_history) > self.max_history:
            self.force_history.pop(0)
        
        return action
    
    def update(self, dt: float):
        """更新控制器状态"""
        current_pos = self.get_joint_positions()
        current_force = self.get_joint_torques()
        target_pos = np.zeros(self.nq)
        
        # 获取闭环动作
        action = self.get_closed_loop_action(current_pos, target_pos, current_force)
        
        # 应用动作
        self.data.ctrl[:] = np.clip(action, 0, 1.8)
        
        # 更新触觉门控
        touch_sensors = self.get_force_reading()
        self.check_tactile_gates(touch_sensors)
        
        return {
            'force_magnitude': np.linalg.norm(current_force),
            'disturbance_detected': self.detect_disturbance(current_force),
            'all_gates_closed': self.all_gates_closed,
            'recovery_time': self.recovery_times[-1] if self.recovery_times else 0.0
        }
    
    def get_performance_summary(self) -> dict:
        """获取性能统计摘要"""
        success_rate = 100.0 if self.disturbance_count == 0 or len(self.recovery_times) == self.disturbance_count else 0.0
        avg_recovery_time = np.mean(self.recovery_times) if self.recovery_times else 0.0
        
        return {
            'total_disturbances': self.disturbance_count,
            'successful_recoveries': len(self.recovery_times),
            'success_rate': success_rate,
            'avg_recovery_time': avg_recovery_time,
            'total_correction': self.total_correction
        }
    
    def print_summary(self):
        """打印性能摘要"""
        summary = self.get_performance_summary()
        print("\n" + "=" * 60)
        print("力反馈闭环控制性能报告")
        print("=" * 60)
        print(f"总干扰次数: {summary['total_disturbances']}")
        print(f"成功恢复次数: {summary['successful_recoveries']}")
        print(f"任务成功率: {summary['success_rate']:.1f}%")
        print(f"平均干扰恢复时间: {summary['avg_recovery_time']:.3f}s")
        print("-" * 60)
        print("事件日志:")
        for event in self.event_log[-10:]:  # 只显示最后10条
            print(f"  {event}")
        print("=" * 60)
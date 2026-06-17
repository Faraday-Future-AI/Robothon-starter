"""
Dexterous Hand Controller - Adaptive Force Control

实现自适应力控制算法，支持多指协调抓取
"""

import numpy as np

class AdaptiveForceController:
    """
    自适应力控制器
    
    使用PD控制结合力反馈实现自适应抓取
    - 位置控制模式：使用PD控制达到目标位置
    - 力控制模式：根据接触力调整抓取力度
    - 混合模式：位置-力混合控制
    """
    
    def __init__(self):
        # PD控制参数 - 调整为更平滑的控制
        self.kp_pos = 1.0   # 位置比例系数（降低减少抖动）
        self.kd_pos = 4.0   # 位置微分系数（增加提高阻尼）
        
        # 力控制参数
        self.kp_force = 0.1  # 力比例系数（降低减少力控制抖动）
        self.max_force = 2.0  # 最大抓取力（降低减少冲击）
        
        # 自适应参数
        self.force_threshold = 0.2  # 接触力阈值
        self.adaptation_rate = 0.002  # 自适应速率（降低更平滑）
        
        # 目标力（每个手指）
        self.target_forces = np.array([1.5, 1.2, 1.2, 1.0, 0.8])
        
        # 手指角度限制
        self.min_angles = np.zeros(15)
        self.max_angles = np.array([
            0.5, 1.5, 1.0,   # 大拇指
            1.5, 1.5, 1.0,   # 食指
            1.5, 1.5, 1.0,   # 中指
            1.5, 1.5, 1.0,   # 无名指
            1.5, 1.5, 1.0    # 小指
        ])
        
        # 控制模式: 'position', 'force', 'hybrid'
        self.control_mode = 'hybrid'
        
        # 低通滤波器参数
        self.filter_alpha = 0.1  # 滤波系数，越小越平滑
        self.prev_control = np.zeros(15)  # 上一次控制量
        
        # 控制量限制
        self.max_torque = 10.0  # 最大力矩
        self.max_torque_rate = 2.0  # 最大力矩变化率
        
    def compute_control(self, finger_qpos, finger_qvel, force_sensors):
        """
        计算控制量
        
        参数:
            finger_qpos: 手指关节位置 (15维)
            finger_qvel: 手指关节速度 (15维)
            force_sensors: 力传感器数据 (5个手指 x 3维力向量)
        
        返回:
            control: 控制力矩 (15维)
        """
        # 计算当前接触力（取每个手指力的模）
        finger_forces = np.linalg.norm(force_sensors, axis=1)
        
        if self.control_mode == 'position':
            # 纯位置控制
            control = self._position_control(finger_qpos, finger_qvel)
            
        elif self.control_mode == 'force':
            # 纯力控制
            control = self._force_control(finger_qpos, finger_qvel, finger_forces)
            
        else:
            # 混合控制
            control = self._hybrid_control(finger_qpos, finger_qvel, finger_forces)
        
        # 应用低通滤波减少抖动
        control = self._low_pass_filter(control)
        
        # 限制力矩变化率
        control = self._limit_torque_rate(control)
        
        # 限制最大力矩
        control = np.clip(control, -self.max_torque, self.max_torque)
        
        # 保存当前控制量用于下次滤波
        self.prev_control = control.copy()
        
        return control
    
    def _low_pass_filter(self, control):
        """应用低通滤波器平滑控制信号"""
        return self.filter_alpha * control + (1 - self.filter_alpha) * self.prev_control
    
    def _limit_torque_rate(self, control):
        """限制力矩变化率，防止突变"""
        delta = control - self.prev_control
        delta = np.clip(delta, -self.max_torque_rate, self.max_torque_rate)
        return self.prev_control + delta
    
    def _position_control(self, qpos, qvel):
        """纯位置PD控制"""
        target_pos = self._get_target_position()
        error = target_pos - qpos
        return self.kp_pos * error - self.kd_pos * qvel
    
    def _force_control(self, qpos, qvel, forces):
        """纯力控制"""
        control = np.zeros(15)
        
        # 对每个手指应用力控制
        finger_indices = [0, 3, 6, 9, 12]  # 每个手指的第一个关节索引
        
        for i, idx in enumerate(finger_indices):
            force_error = self.target_forces[i] - forces[i]
            
            # 根据力误差调整位置
            pos_adjustment = self.kp_force * force_error
            
            # 计算控制量
            control[idx:idx+3] = self.kp_pos * pos_adjustment - self.kd_pos * qvel[idx:idx+3]
        
        return control
    
    def _hybrid_control(self, qpos, qvel, forces):
        """
        混合位置-力控制
        
        - 当接触力低于阈值时，使用位置控制接近物体
        - 当接触力高于阈值时，切换到力控制维持抓取力
        """
        control = np.zeros(15)
        
        finger_indices = [0, 3, 6, 9, 12]
        
        for i, idx in enumerate(finger_indices):
            if forces[i] < self.force_threshold:
                # 位置控制模式：继续闭合手指
                target_pos = self.max_angles[idx:idx+3] * 0.8
                error = target_pos - qpos[idx:idx+3]
                control[idx:idx+3] = self.kp_pos * error - self.kd_pos * qvel[idx:idx+3]
            else:
                # 力控制模式：维持目标力
                force_error = self.target_forces[i] - forces[i]
                pos_adjustment = self.kp_force * force_error * self.adaptation_rate
                
                # 限制调整量
                pos_adjustment = np.clip(pos_adjustment, -0.01, 0.01)
                
                target_pos = qpos[idx:idx+3] + pos_adjustment
                target_pos = np.clip(target_pos, self.min_angles[idx:idx+3], self.max_angles[idx:idx+3])
                
                error = target_pos - qpos[idx:idx+3]
                control[idx:idx+3] = self.kp_pos * error - self.kd_pos * qvel[idx:idx+3]
        
        return control
    
    def _get_target_position(self):
        """获取目标位置（抓取姿态）"""
        return np.array([
            0.3, 0.8, 0.5,   # 大拇指
            0.6, 0.8, 0.5,   # 食指
            0.6, 0.8, 0.5,   # 中指
            0.5, 0.6, 0.4,   # 无名指
            0.3, 0.4, 0.2    # 小指
        ])
    
    def set_control_mode(self, mode):
        """设置控制模式"""
        if mode in ['position', 'force', 'hybrid']:
            self.control_mode = mode
        else:
            raise ValueError(f"Unknown control mode: {mode}")
    
    def update_target_force(self, finger_idx, force):
        """更新目标力"""
        if 0 <= finger_idx < 5:
            self.target_forces[finger_idx] = np.clip(force, 0, self.max_force)

class GraspPlanner:
    """
    抓取规划器
    
    根据物体类型规划抓取策略
    """
    
    def __init__(self):
        self.object_types = {
            'box': self._plan_box_grasp,
            'sphere': self._plan_sphere_grasp,
            'cylinder': self._plan_cylinder_grasp,
            'ellipsoid': self._plan_ellipsoid_grasp,
            'capsule': self._plan_capsule_grasp,
            'tetra': self._plan_tetra_grasp
        }
        
    def plan_grasp(self, object_type):
        """规划抓取姿态"""
        if object_type in self.object_types:
            return self.object_types[object_type]()
        else:
            return self._plan_default_grasp()
    
    def _plan_box_grasp(self):
        """立方体抓取：使用食指、中指、无名指和大拇指"""
        return {
            'target_angles': np.array([
                0.4, 0.9, 0.6,   # 大拇指 - 强力夹紧
                0.7, 0.9, 0.6,   # 食指
                0.7, 0.9, 0.6,   # 中指
                0.6, 0.7, 0.5,   # 无名指
                0.2, 0.3, 0.1    # 小指 - 辅助
            ]),
            'target_forces': np.array([2.5, 2.0, 2.0, 1.8, 0.5]),
            'description': '立方体抓取 - 使用四根手指夹紧'
        }
    
    def _plan_sphere_grasp(self):
        """球体抓取：五指包围"""
        return {
            'target_angles': np.array([
                0.3, 0.7, 0.4,   # 大拇指
                0.5, 0.7, 0.4,   # 食指
                0.5, 0.7, 0.4,   # 中指
                0.4, 0.6, 0.3,   # 无名指
                0.2, 0.3, 0.2    # 小指
            ]),
            'target_forces': np.array([1.5, 1.5, 1.5, 1.2, 0.8]),
            'description': '球体抓取 - 五指包围式抓取'
        }
    
    def _plan_cylinder_grasp(self):
        """圆柱体抓取：拇指和食指夹住"""
        return {
            'target_angles': np.array([
                0.5, 1.0, 0.7,   # 大拇指 - 强力
                0.8, 1.0, 0.7,   # 食指 - 强力
                0.3, 0.4, 0.2,   # 中指 - 辅助
                0.2, 0.3, 0.1,   # 无名指
                0.1, 0.2, 0.1    # 小指
            ]),
            'target_forces': np.array([3.0, 3.0, 0.5, 0.3, 0.2]),
            'description': '圆柱体抓取 - 拇指食指夹持'
        }
    
    def _plan_ellipsoid_grasp(self):
        """椭球体抓取：调整接触点"""
        return {
            'target_angles': np.array([
                0.35, 0.8, 0.5,   # 大拇指
                0.6, 0.8, 0.5,   # 食指
                0.6, 0.8, 0.5,   # 中指
                0.5, 0.6, 0.4,   # 无名指
                0.25, 0.35, 0.2   # 小指
            ]),
            'target_forces': np.array([1.8, 1.6, 1.6, 1.4, 0.8]),
            'description': '椭球体抓取 - 自适应接触'
        }
    
    def _plan_capsule_grasp(self):
        """胶囊体抓取：端部夹持"""
        return {
            'target_angles': np.array([
                0.45, 0.9, 0.6,   # 大拇指
                0.75, 0.95, 0.65, # 食指
                0.4, 0.5, 0.3,    # 中指
                0.2, 0.3, 0.2,    # 无名指
                0.1, 0.2, 0.1     # 小指
            ]),
            'target_forces': np.array([2.8, 2.8, 0.6, 0.4, 0.2]),
            'description': '胶囊体抓取 - 端部夹持'
        }
    
    def _plan_tetra_grasp(self):
        """四面体抓取：顶点接触"""
        return {
            'target_angles': np.array([
                0.4, 0.85, 0.55,  # 大拇指
                0.65, 0.85, 0.55, # 食指
                0.65, 0.85, 0.55, # 中指
                0.55, 0.7, 0.45,  # 无名指
                0.3, 0.4, 0.25    # 小指
            ]),
            'target_forces': np.array([2.0, 1.8, 1.8, 1.5, 1.0]),
            'description': '四面体抓取 - 顶点接触'
        }
    
    def _plan_default_grasp(self):
        """默认抓取策略"""
        return {
            'target_angles': np.array([
                0.3, 0.8, 0.5,   # 大拇指
                0.6, 0.8, 0.5,   # 食指
                0.6, 0.8, 0.5,   # 中指
                0.5, 0.6, 0.4,   # 无名指
                0.3, 0.4, 0.2    # 小指
            ]),
            'target_forces': np.array([2.0, 1.5, 1.5, 1.2, 1.0]),
            'description': '默认抓取策略'
        }
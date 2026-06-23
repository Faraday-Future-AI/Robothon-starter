"""Aegis Franka Panda Smart Manipulation - 抓取模块

包含: 力估计、滑移检测、接触分类、抓取规划
"""

import numpy as np
from typing import Dict, List, Optional
from .types import GraspPlan


class ForceEstimator:
    """力估计器"""
    
    def __init__(self, model):
        """初始化力估计器
        
        参数:
            model: MuJoCo模型对象
        """
        self.model = model
        self.force_history = []
        self.max_history = 100
    
    def estimate_force(self, data) -> Dict:
        """估计接触力
        
        参数:
            data: MuJoCo数据对象
            
        返回:
            力估计结果
        """
        import mujoco
        
        # 获取传感器数据
        touch_left = 0.0
        touch_right = 0.0
        
        for i in range(self.model.nsensor):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, i)
            if name and "touch" in name.lower():
                sensor_data = mujoco.mj_sensorData(self.model, data, i)
                if "left" in name.lower():
                    touch_left = sensor_data[0]
                elif "right" in name.lower():
                    touch_right = sensor_data[0]
        
        # 总接触力
        total_force = touch_left + touch_right
        
        # 力的历史记录
        self.force_history.append(total_force)
        if len(self.force_history) > self.max_history:
            self.force_history.pop(0)
        
        # 力的变化率
        force_rate = 0.0
        if len(self.force_history) >= 2:
            force_rate = self.force_history[-1] - self.force_history[-2]
        
        return {
            "touch_left": touch_left,
            "touch_right": touch_right,
            "total_force": total_force,
            "force_rate": force_rate,
            "is_contact": total_force > 0.1,
            "force_stable": abs(force_rate) < 0.05
        }
    
    def reset(self):
        """重置力历史"""
        self.force_history.clear()


class SlipDetector:
    """滑移检测器"""
    
    def __init__(self, threshold: float = 0.1):
        """初始化滑移检测器
        
        参数:
            threshold: 力变化率阈值
        """
        self.threshold = threshold
        self.force_buffer = []
        self.buffer_size = 10
    
    def detect_slip(self, force_data: Dict) -> Dict:
        """检测滑移
        
        参数:
            force_data: 力估计结果
            
        返回:
            滑移检测结果
        """
        force_rate = force_data.get("force_rate", 0.0)
        total_force = force_data.get("total_force", 0.0)
        
        # 更新缓冲区
        self.force_buffer.append(total_force)
        if len(self.force_buffer) > self.buffer_size:
            self.force_buffer.pop(0)
        
        # 计算力方差
        if len(self.force_buffer) >= 3:
            force_var = np.var(self.force_buffer)
        else:
            force_var = 0.0
        
        # 滑移判断
        is_slipping = (
            abs(force_rate) > self.threshold or  # 力变化率过大
            (total_force > 0.5 and force_var > 0.01)  # 力不稳定
        )
        
        return {
            "is_slipping": is_slipping,
            "force_rate": force_rate,
            "force_variance": force_var,
            "threshold": self.threshold
        }
    
    def reset(self):
        """重置缓冲区"""
        self.force_buffer.clear()


class ContactClassifier:
    """接触分类器"""
    
    def __init__(self):
        """初始化接触分类器"""
        self.state = "free"  # free/contact/grasp/stable
        self.state_history = []
    
    def classify(self, force_data: Dict, slip_data: Dict) -> Dict:
        """分类接触状态
        
        参数:
            force_data: 力估计结果
            slip_data: 滑移检测结果
            
        返回:
            接触分类结果
        """
        total_force = force_data.get("total_force", 0.0)
        is_contact = force_data.get("is_contact", False)
        is_slipping = slip_data.get("is_slipping", False)
        force_stable = force_data.get("force_stable", False)
        
        # 状态转换逻辑
        if not is_contact:
            new_state = "free"
        elif is_slipping:
            new_state = "contact"  # 正在调整
        elif force_stable and total_force > 2.0:
            new_state = "stable"
        elif total_force > 0.5:
            new_state = "grasp"
        else:
            new_state = "contact"
        
        # 更新状态
        self.state = new_state
        self.state_history.append(new_state)
        if len(self.state_history) > 100:
            self.state_history.pop(0)
        
        return {
            "state": new_state,
            "force": total_force,
            "is_stable": force_stable and not is_slipping,
            "transition": len(self.state_history) > 1 and self.state_history[-2] != new_state
        }
    
    def reset(self):
        """重置分类器"""
        self.state = "free"
        self.state_history.clear()


class GraspPlanner:
    """抓取规划器"""
    
    def __init__(self, kinematics):
        """初始化抓取规划器
        
        参数:
            kinematics: KinematicsSolver实例
        """
        self.kinematics = kinematics
    
    def compute_approach_vector(self, object_pos: np.ndarray,
                                camera_pos: Optional[np.ndarray] = None) -> np.ndarray:
        """计算抓取接近向量
        
        参数:
            object_pos: 物体位置 (3,)
            camera_pos: 相机位置 (3,), 可选
            
        返回:
            接近向量 (3,)
        """
        if camera_pos is None:
            camera_pos = np.array([0, -2, 1.5])
        
        # 从相机方向接近
        approach = object_pos - camera_pos
        approach = approach / np.linalg.norm(approach)
        
        return approach
    
    def compute_grasp_pose(self, object_pos: np.ndarray,
                          approach_vec: np.ndarray) -> GraspPlan:
        """计算完整抓取位姿
        
        参数:
            object_pos: 物体位置 (3,)
            approach_vec: 接近向量 (3,)
            
        返回:
            抓取规划
        """
        # 接近位置 (物体上方10cm)
        approach_pos = object_pos + 0.1 * approach_vec
        
        # 抓取位置 (物体位置)
        grasp_pos = object_pos.copy()
        
        # 提升位置 (物体上方15cm)
        lift_pos = object_pos + 0.15 * np.array([0, 0, 1])
        
        # 接近姿态 (朝下)
        approach_quat = np.array([0, 1, 0, 0])  # 朝下的四元数
        
        # 抓取宽度
        grasp_width = 0.04  # 4cm
        
        return GraspPlan(
            approach_pos=approach_pos,
            grasp_pos=grasp_pos,
            lift_pos=lift_pos,
            approach_quat=approach_quat,
            grasp_width=grasp_width
        )
    
    def pre_grasp_position(self, object_pos: np.ndarray,
                          offset: float = 0.1) -> np.ndarray:
        """计算预抓取位置
        
        参数:
            object_pos: 物体位置 (3,)
            offset: 上方偏移量 (米)
            
        返回:
            预抓取位置 (3,)
        """
        return object_pos + np.array([0, 0, offset])


__all__ = ["ForceEstimator", "SlipDetector", "ContactClassifier", "GraspPlanner"]

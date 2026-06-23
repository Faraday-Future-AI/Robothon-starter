"""Aegis Franka Panda Smart Manipulation - 工具模块

包含: 碰撞检测、工作空间分析、轨迹记录
"""

import numpy as np
from typing import Dict, List
from .types import TrajectoryPoint


class CollisionDetector:
    """碰撞检测器"""
    
    def __init__(self, model):
        """初始化碰撞检测器
        
        参数:
            model: MuJoCo模型对象
        """
        self.model = model
    
    def detect_collision(self, data) -> Dict:
        """检测碰撞
        
        参数:
            data: MuJoCo数据对象
            
        返回:
            碰撞检测结果
        """
        import mujoco
        
        # 检查接触点
        collision_pairs = []
        
        for i in range(data.ncon):
            contact = data.contact[i]
            
            # 获取接触的两个geom名称
            geom1_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1)
            geom2_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2)
            
            if geom1_name and geom2_name:
                collision_pairs.append({
                    "geom1": geom1_name,
                    "geom2": geom2_name,
                    "distance": contact.dist,
                    "force": np.linalg.norm(contact.frame[:3])
                })
        
        return {
            "num_contacts": data.ncon,
            "has_collision": data.ncon > 0,
            "pairs": collision_pairs
        }


class WorkspaceAnalyzer:
    """工作空间分析器"""
    
    def __init__(self, kinematics):
        """初始化工作空间分析器
        
        参数:
            kinematics: KinematicsSolver实例
        """
        self.kinematics = kinematics
    
    def analyze_workspace(self, data, num_samples: int = 1000) -> Dict:
        """分析工作空间
        
        参数:
            data: MuJoCo数据对象
            num_samples: 采样数
            
        返回:
            工作空间分析结果
        """
        positions = []
        
        for _ in range(num_samples):
            # 随机关节位置
            qpos = np.random.uniform(
                low=[-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
                high=[2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973]
            )
            
            # 计算末端位置
            pos, _ = self.kinematics.forward_kinematics(data, qpos)
            positions.append(pos)
        
        positions = np.array(positions)
        
        return {
            "num_samples": num_samples,
            "workspace_center": positions.mean(axis=0).tolist(),
            "workspace_range": {
                "x": [positions[:, 0].min(), positions[:, 0].max()],
                "y": [positions[:, 1].min(), positions[:, 1].max()],
                "z": [positions[:, 2].min(), positions[:, 2].max()]
            },
            "reachability": len(positions) / num_samples
        }


class TrajectoryRecorder:
    """轨迹记录器"""
    
    def __init__(self):
        """初始化轨迹记录器"""
        self.trajectory = []
        self.force_data = []
    
    def record(self, qpos: np.ndarray, force: float = 0.0,
              timestamp: float = 0.0) -> None:
        """记录轨迹点
        
        参数:
            qpos: 关节位置 (7,)
            force: 力传感器数据
            timestamp: 时间戳
        """
        self.trajectory.append({
            "qpos": qpos.copy(),
            "timestamp": timestamp
        })
        self.force_data.append(force)
    
    def get_trajectory(self) -> List[Dict]:
        """获取记录的轨迹
        
        返回:
            轨迹列表
        """
        return self.trajectory
    
    def get_force_profile(self) -> List[float]:
        """获取力曲线
        
        返回:
            力数据列表
        """
        return self.force_data
    
    def clear(self):
        """清除记录"""
        self.trajectory.clear()
        self.force_data.clear()
    
    def to_numpy(self):
        """转换为NumPy数组
        
        返回:
            (qpos_array, force_array)
        """
        if not self.trajectory:
            return np.array([]), np.array([])
        
        qpos_array = np.array([p["qpos"] for p in self.trajectory])
        force_array = np.array(self.force_data)
        
        return qpos_array, force_array


__all__ = ["CollisionDetector", "WorkspaceAnalyzer", "TrajectoryRecorder"]

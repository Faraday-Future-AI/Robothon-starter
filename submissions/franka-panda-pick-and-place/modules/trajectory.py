"""Aegis Franka Panda Smart Manipulation - 轨迹规划模块

包含: 最小抖动轨迹、插值、SLERP、避障
"""

import numpy as np
from typing import List
from .types import TrajectoryPoint


class TrajectoryPlanner:
    """轨迹规划器"""
    
    def __init__(self, kinematics):
        """初始化轨迹规划器
        
        参数:
            kinematics: KinematicsSolver实例
        """
        self.kinematics = kinematics
    
    def minimum_jerk_trajectory(self, q_start: np.ndarray, q_end: np.ndarray,
                                duration: float = 2.0, dt: float = 0.01) -> List[TrajectoryPoint]:
        """最小抖动轨迹生成
        
        参数:
            q_start: 起始关节位置 (7,)
            q_end: 终止关节位置 (7,)
            duration: 轨迹时长 (秒)
            dt: 时间步长 (秒)
            
        返回:
            轨迹点列表
        """
        points = []
        t = 0.0
        
        while t <= duration:
            # 5次多项式: s(t) = 10(t/T)^3 - 15(t/T)^4 + 6(t/T)^5
            s = t / duration
            poly = 10 * s**3 - 15 * s**4 + 6 * s**5
            
            # 位置
            q = q_start + poly * (q_end - q_start)
            
            # 速度
            s_dot = (30 * s**2 - 60 * s**3 + 30 * s**4) / duration
            q_dot = s_dot * (q_end - q_start)
            
            # 加速度
            s_ddot = (60 * s - 180 * s**2 + 120 * s**3) / duration**2
            q_ddot = s_ddot * (q_end - q_start)
            
            points.append(TrajectoryPoint(time=t, position=q, velocity=q_dot, acceleration=q_ddot))
            t += dt
        
        return points
    
    def linear_interpolation_joint(self, q_start: np.ndarray, q_end: np.ndarray,
                                   num_points: int = 50) -> List[TrajectoryPoint]:
        """关节空间线性插值
        
        参数:
            q_start: 起始关节位置 (7,)
            q_end: 终止关节位置 (7,)
            num_points: 插值点数
            
        返回:
            轨迹点列表
        """
        points = []
        for i in range(num_points):
            t = i / (num_points - 1)
            q = q_start + t * (q_end - q_start)
            points.append(TrajectoryPoint(time=t, position=q))
        return points
    
    def linear_interpolation_cartesian(self, pose_start, pose_end,
                                       num_points: int = 50) -> List[TrajectoryPoint]:
        """笛卡尔空间线性插值 (含SLERP姿态插值)
        
        参数:
            pose_start: 起始位姿 (CartesianPose)
            pose_end: 终止位姿 (CartesianPose)
            num_points: 插值点数
            
        返回:
            轨迹点列表
        """
        points = []
        for i in range(num_points):
            t = i / (num_points - 1)
            
            # 位置线性插值
            pos = pose_start.position + t * (pose_end.position - pose_start.position)
            
            # 姿态SLERP
            orient = self._slerp(pose_start.orientation, pose_end.orientation, t)
            
            points.append(TrajectoryPoint(time=t, position=pos, velocity=np.zeros(7)))
        
        return points
    
    def _slerp(self, q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
        """球面线性插值 (SLERP)
        
        参数:
            q0: 起始四元数 (4,)
            q1: 终止四元数 (4,)
            t: 插值参数 [0, 1]
            
        返回:
            插值四元数 (4,)
        """
        dot = np.dot(q0, q1)
        
        # 确保最短路径
        if dot < 0:
            q1 = -q1
            dot = -dot
        
        # 如果四元数接近，使用线性插值
        if dot > 0.9995:
            result = q0 + t * (q1 - q0)
            return result / np.linalg.norm(result)
        
        theta = np.arccos(np.clip(dot, -1, 1))
        sin_theta = np.sin(theta)
        
        w0 = np.sin((1 - t) * theta) / sin_theta
        w1 = np.sin(t * theta) / sin_theta
        
        return w0 * q0 + w1 * q1
    
    def obstacle_avoidance(self, q_current: np.ndarray,
                          obstacles: list, safety_margin: float = 0.1) -> np.ndarray:
        """人工势场法避障
        
        参数:
            q_current: 当前关节位置 (7,)
            obstacles: 障碍物列表 [{pos, radius}]
            safety_margin: 安全裕度
            
        返回:
            修正后的关节位置 (7,)
        """
        # 计算雅可比
        import mujoco
        data = mujoco.MjData(self.kinematics.model)
        data.qpos[:7] = q_current
        mujoco.mj_forward(self.kinematics.model, data)
        
        site_id = mujoco.mj_name2id(self.kinematics.model, mujoco.mjtObj.mjOBJ_SITE, "grip")
        if site_id < 0:
            site_id = 0
        
        jac_pos = np.zeros((3, self.kinematics.model.nv))
        jac_rot = np.zeros((3, self.kinematics.model.nv))
        mujoco.mj_jacSite(self.kinematics.model, data, jac_pos, jac_rot, site_id)
        
        # 避障力
        ee_pos = data.site_xpos[site_id].copy()
        repulsive_force = np.zeros(3)
        
        for obs in obstacles:
            diff = ee_pos - np.array(obs['pos'])
            dist = np.linalg.norm(diff)
            min_dist = obs.get('radius', 0.1) + safety_margin
            
            if dist < min_dist:
                # 排斥力: F = k * (1/d - 1/d0) * (1/d^2) * 方向
                k = 1.0
                force_mag = k * (1/dist - 1/min_dist) * (1/dist**2)
                repulsive_force += force_mag * (diff / dist)
        
        # 转换到关节空间
        JtJ_inv = np.linalg.inv(jac_pos.T @ jac_pos + 0.01 * np.eye(7))
        dq = JtJ_inv @ jac_pos.T @ repulsive_force
        
        return q_current + 0.1 * dq  # 限制步长


__all__ = ["TrajectoryPlanner"]

"""Aegis Franka Panda Smart Manipulation - 控制模块

包含: 阻抗控制、自适应阻抗、视觉伺服
"""

import numpy as np
from typing import Optional


class ImpedanceController:
    """阻抗控制器"""
    
    def __init__(self, kinematics):
        """初始化阻抗控制器
        
        参数:
            kinematics: KinematicsSolver实例
        """
        self.kinematics = kinematics
        
        # 默认阻抗参数
        self.K = np.diag([500, 500, 500, 100, 100, 100])  # 刚度矩阵
        self.B = np.diag([50, 50, 50, 20, 20, 20])  # 阻尼矩阵
    
    def impedance_control(self, data, target_pos: np.ndarray,
                         target_orient: Optional[np.ndarray] = None,
                         K: Optional[np.ndarray] = None,
                         B: Optional[np.ndarray] = None) -> np.ndarray:
        """笛卡尔阻抗控制
        
        参数:
            data: MuJoCo数据对象
            target_pos: 目标位置 (3,)
            target_orient: 目标姿态 (4,), 可选
            K: 刚度矩阵 (6x6), 可选
            B: 阻尼矩阵 (6x6), 可选
            
        返回:
            关节力矩 (7,)
        """
        if K is None:
            K = self.K
        if B is None:
            B = self.B
        
        # 获取当前末端位姿
        import mujoco
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "grip")
        if site_id < 0:
            site_id = 0
        
        current_pos = data.site_xpos[site_id].copy()
        
        # 位置误差
        pos_error = target_pos - current_pos
        
        # 计算雅可比
        qpos = data.qpos[:7].copy()
        jac_pos, jac_rot = self.kinematics.get_jacobian(data, qpos)
        
        # 组合雅可比
        J = np.vstack([jac_pos, jac_rot])
        
        # 阻抗控制律: F = K * e - B * dx
        # 简化: 只用位置误差
        F = K[:3, :3] @ pos_error
        
        # 转换到关节力矩
        tau = J.T @ np.hstack([F, np.zeros(3)])
        
        return tau
    
    def adaptive_impedance(self, data, target_pos: np.ndarray,
                          phase: str = "approach",
                          force_error: float = 0.0) -> np.ndarray:
        """自适应阻抗控制
        
        根据任务阶段调整阻抗参数
        
        参数:
            data: MuJoCo数据对象
            target_pos: 目标位置 (3,)
            phase: 任务阶段 (approach/grasp/lift/transport/place)
            force_error: 力误差
            
        返回:
            关节力矩 (7,)
        """
        # 阶段相关的阻抗参数
        phase_params = {
            "approach": {"K_scale": 0.3, "B_scale": 0.5},  # 柔顺接近
            "grasp": {"K_scale": 1.0, "B_scale": 1.0},    # 刚性抓取
            "lift": {"K_scale": 0.8, "B_scale": 0.8},     # 稳定提升
            "transport": {"K_scale": 0.6, "B_scale": 0.6}, # 平稳运输
            "place": {"K_scale": 0.4, "B_scale": 0.4},    # 柔和放置
        }
        
        params = phase_params.get(phase, phase_params["approach"])
        
        # 调整刚度和阻尼
        K = np.diag([500, 500, 500, 100, 100, 100]) * params["K_scale"]
        B = np.diag([50, 50, 50, 20, 20, 20]) * params["B_scale"]
        
        # 根据力误差进一步调整
        if abs(force_error) > 1.0:
            # 力误差大时降低刚度
            K *= 0.7
        
        return self.impedance_control(data, target_pos, K=K, B=B)
    
    def visual_servoing(self, data, target_pixel: np.ndarray,
                       camera_matrix: np.ndarray,
                       current_qpos: np.ndarray,
                       gain: float = 0.5) -> np.ndarray:
        """视觉伺服控制 (IBVS)
        
        基于图像的视觉伺服
        
        参数:
            data: MuJoCo数据对象
            target_pixel: 目标像素坐标 (2,)
            camera_matrix: 相机内参矩阵 (3x3)
            current_qpos: 当前关节位置 (7,)
            gain: 控制增益
            
        返回:
            关节速度 (7,)
        """
        import mujoco
        
        # 获取当前图像特征
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "grip")
        if site_id < 0:
            site_id = 0
        
        # 3D到2D投影 (简化)
        world_pos = data.site_xpos[site_id].copy()
        
        # 简化的投影 (假设相机在固定位置)
        cam_pos = np.array([0, -2, 1.5])
        cam_look = np.array([0, 0, 0])
        
        # 投影到图像平面
        relative = world_pos - cam_pos
        fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
        cx, cy = camera_matrix[0, 2], camera_matrix[1, 2]
        
        # 简化的透视投影
        z = max(relative[2], 0.1)
        current_pixel = np.array([
            fx * relative[0] / z + cx,
            fy * relative[1] / z + cy
        ])
        
        # 图像误差
        pixel_error = target_pixel - current_pixel
        
        # 计算图像雅可比
        jac_pos, jac_rot = self.kinematics.get_jacobian(data, current_qpos)
        
        # 简化的图像雅可比
        J_image = np.zeros((2, 7))
        J_image[0, :] = fx / z * jac_pos[0, :7]
        J_image[1, :] = fy / z * jac_pos[1, :7]
        
        # 计算关节速度
        JtJ_inv = np.linalg.inv(J_image.T @ J_image + 0.01 * np.eye(7))
        dq = gain * JtJ_inv @ J_image.T @ pixel_error
        
        return dq


__all__ = ["ImpedanceController"]

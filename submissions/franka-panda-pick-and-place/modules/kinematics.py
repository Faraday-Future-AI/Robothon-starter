"""Aegis Franka Panda Smart Manipulation - 运动学模块

包含: 正运动学、逆运动学、雅可比矩阵、冗余解析
"""

import numpy as np
from typing import Tuple, Optional


class KinematicsSolver:
    """运动学求解器"""
    
    def __init__(self, model):
        """初始化运动学求解器
        
        参数:
            model: MuJoCo模型对象
        """
        self.model = model
        self._jac_pos = np.zeros((3, model.nv))
        self._jac_rot = np.zeros((3, model.nv))
    
    def forward_kinematics(self, data, qpos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """正运动学计算末端位姿
        
        参数:
            data: MuJoCo数据对象
            qpos: 关节位置 (7,)
            
        返回:
            (position, orientation): 位置和四元数姿态
        """
        # 设置关节位置
        data.qpos[:7] = qpos
        import mujoco
        mujoco.mj_forward(self.model, data)
        
        # 获取末端执行器位置
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "grip")
        if site_id < 0:
            site_id = 0
        
        position = data.site_xpos[site_id].copy()
        orientation = data.site_xquat[site_id].copy()
        
        return position, orientation
    
    def get_jacobian(self, data, qpos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """计算雅可比矩阵 (6×7)
        
        参数:
            data: MuJoCo数据对象
            qpos: 关节位置 (7,)
            
        返回:
            (jac_pos, jac_rot): 位置雅可比和旋转雅可比
        """
        data.qpos[:7] = qpos
        import mujoco
        mujoco.mj_forward(self.model, data)
        
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "grip")
        if site_id < 0:
            site_id = 0
        
        mujoco.mj_jacSite(self.model, data, self._jac_pos, self._jac_rot, site_id)
        
        return self._jac_pos.copy(), self._jac_rot.copy()
    
    def inverse_kinematics(self, data, target_pos: np.ndarray, 
                          target_orient: Optional[np.ndarray] = None,
                          max_iter: int = 100, tol: float = 1e-4) -> Optional[np.ndarray]:
        """逆运动学求解 (解析法+迭代优化)
        
        参数:
            data: MuJoCo数据对象
            target_pos: 目标位置 (3,)
            target_orient: 目标姿态四元数 (4,), 可选
            max_iter: 最大迭代次数
            tol: 收敛阈值
            
        返回:
            关节位置 (7,) 或 None (求解失败)
        """
        qpos = data.qpos[:7].copy()
        
        for i in range(max_iter):
            # 计算当前末端位姿
            pos, orient = self.forward_kinematics(data, qpos)
            
            # 位置误差
            pos_error = target_pos - pos
            
            if np.linalg.norm(pos_error) < tol:
                return qpos
            
            # 计算雅可比
            jac_pos, jac_rot = self.get_jacobian(data, qpos)
            
            # 阻尼最小二乘解
            damping = 0.1
            JTJ = jac_pos.T @ jac_pos + damping * np.eye(jac_pos.shape[1])
            dq = np.linalg.solve(JTJ, jac_pos.T @ pos_error)
            
            # 更新关节位置
            qpos = qpos + dq
            
            # 关节限位约束
            limits_low = np.array([-2.8973, -1.7628, -2.8973, -3.0718,
                                   -2.8973, -0.0175, -2.8973])
            limits_high = np.array([2.8973, 1.7628, 2.8973, -0.0698,
                                    2.8973, 3.7525, 2.8973])
            qpos = np.clip(qpos, limits_low, limits_high)
        
        return None  # 未收敛
    
    def redundancy_resolution(self, qpos: np.ndarray, 
                             target_pos: np.ndarray,
                             null_gain: float = 0.5) -> np.ndarray:
        """冗余解析 (零空间优化)
        
        利用7自由度冗余度优化关节构型，避免奇异点
        
        参数:
            qpos: 当前关节位置 (7,)
            target_pos: 目标末端位置 (3,)
            null_gain: 零空间增益
            
        返回:
            优化后的关节位置 (7,)
        """
        # 计算雅可比
        import mujoco
        data = mujoco.MjData(self.model)
        data.qpos[:7] = qpos
        mujoco.mj_forward(self.model, data)
        
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "grip")
        if site_id < 0:
            site_id = 0
        
        jac_pos = np.zeros((3, self.model.nv))
        jac_rot = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, data, jac_pos, jac_rot, site_id)
        
        # 伪逆
        J6 = jac_pos
        JtJ_inv = np.linalg.inv(J6.T @ J6 + 0.01 * np.eye(7))
        
        # 零空间投影矩阵
        N = np.eye(7) - JtJ_inv @ J6.T @ J6
        
        # 优化目标: 关节远离限位中点
        joint_mid = np.array([0, 0, 0, -1.57079, 0, 1.57079, 0])
        null_gradient = -(qpos - joint_mid)
        
        # 零空间修正
        dq_null = null_gain * N @ null_gradient
        
        return qpos + dq_null


__all__ = ["KinematicsSolver"]

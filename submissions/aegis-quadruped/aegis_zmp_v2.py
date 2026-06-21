#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aegis四足机器人 - V2增强版控制器
新增特性：
1. 动态避障系统
2. 地形自适应（斜坡/不平地面）
3. HUD数据输出（实时关节角度/足底力/能量消耗）
4. 增强型ZMP平衡控制
5. 智能路径规划
"""
import numpy as np
import mujoco
import os
import json
from dataclasses import dataclass
from typing import List, Tuple, Dict
import time


@dataclass
class HUDData:
    """HUD显示数据"""
    timestamp: float
    body_pos: np.ndarray
    body_vel: np.ndarray
    foot_forces: List[float]
    joint_angles: Dict[str, float]
    energy_consumption: float
    zmp_position: np.ndarray
    task_name: str
    obstacle_distance: float = 0.0
    terrain_slope: float = 0.0


class DynamicObstacle:
    """动态障碍物"""
    
    def __init__(self, model, data, name: str, pos: np.ndarray, 
                 size: float = 0.3, velocity: np.ndarray = None):
        self.model = model
        self.data = data
        self.name = name
        self.initial_pos = pos.copy()
        self.size = size
        self.velocity = velocity if velocity is not None else np.zeros(3)
        self.active = True
        
    def update(self, dt: float, robot_pos: np.ndarray = None):
        """更新障碍物位置"""
        if not self.active:
            return
            
        # 获取当前身体索引
        body_idx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.name)
        if body_idx == -1:
            return
            
        # 更新位置
        new_pos = self.data.xpos[body_idx].copy() + self.velocity * dt
        self.data.xpos[body_idx] = new_pos
        
    def check_collision(self, robot_pos: np.ndarray, robot_radius: float = 0.4) -> bool:
        """检查与机器人碰撞"""
        if not self.active:
            return False
            
        body_idx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.name)
        if body_idx == -1:
            return False
            
        obs_pos = self.data.xpos[body_idx]
        distance = np.linalg.norm(robot_pos[:2] - obs_pos[:2])
        return distance < (self.size + robot_radius)


class TerrainAdaptor:
    """地形自适应模块"""
    
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.terrain_height_map = None
        self.grid_resolution = 0.1  # 10cm网格
        
    def get_terrain_height(self, x: float, y: float) -> float:
        """获取指定位置的地形高度"""
        # 基础平面
        height = 0.0
        
        # 添加斜坡（x方向）
        if x > 0.5:
            height += (x - 0.5) * 0.1  # 10%斜坡
            
        # 添加不平地面（正弦波）
        height += 0.02 * np.sin(x * 10) * np.cos(y * 10)
        
        return height
    
    def get_terrain_slope(self, x: float, y: float) -> Tuple[float, float]:
        """获取地形坡度（x方向和y方向）"""
        dx = 0.01
        dy = 0.01
        
        h_center = self.get_terrain_height(x, y)
        h_x = self.get_terrain_height(x + dx, y)
        h_y = self.get_terrain_height(x, y + dy)
        
        slope_x = (h_x - h_center) / dx
        slope_y = (h_y - h_center) / dy
        
        return slope_x, slope_y
    
    def adapt_joint_angles(self, base_angles: np.ndarray, 
                          foot_positions: np.ndarray, 
                          terrain_slope: Tuple[float, float]) -> np.ndarray:
        """根据地形调整关节角度"""
        adapted = base_angles.copy()
        
        # 根据坡度调整髋关节角度
        slope_x, slope_y = terrain_slope
        
        # 前腿调整
        adapted[0] += np.deg2rad(slope_x * 10)  # 髋关节pitch
        adapted[4] += np.deg2rad(slope_x * 10)
        
        # 后腿调整
        adapted[8] -= np.deg2rad(slope_x * 10)
        adapted[12] -= np.deg2rad(slope_x * 10)
        
        return adapted


class EnhancedZMPController:
    """增强型ZMP控制器"""
    
    def __init__(self, model, data, base_idx):
        self.model = model
        self.data = data
        self.base_idx = base_idx
        
        # 机器人参数
        self.mass = sum(model.body_mass[i] for i in range(model.nbody))
        self.gravity = np.array([0, 0, -9.81])
        
        # 控制参数
        self.kp_balance = 50.0  # 平衡增益
        self.kd_balance = 10.0  # 阻尼增益
        
    def compute_zmp(self, foot_positions: List[np.ndarray], 
                   foot_forces: List[float]) -> np.ndarray:
        """计算零力矩点 (ZMP)"""
        total_force_z = 0
        zmp = np.zeros(2)
        
        for i in range(len(foot_positions)):
            if foot_forces[i] > 0.1:
                zmp += foot_positions[i][:2] * foot_forces[i]
                total_force_z += foot_forces[i]
        
        if total_force_z > 0.1:
            zmp /= total_force_z
        
        return zmp
    
    def compute_balance_torque(self, zmp: np.ndarray, 
                              target_zmp: np.ndarray = None) -> np.ndarray:
        """计算平衡力矩"""
        if target_zmp is None:
            target_zmp = np.zeros(2)
        
        error = target_zmp - zmp
        torque = self.kp_balance * error
        
        return torque
    
    def get_foot_forces(self) -> List[float]:
        """获取足底接触力"""
        forces = []
        for foot_name in ['FL_foot', 'FR_foot', 'RR_foot', 'RL_foot']:
            foot_idx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, foot_name)
            if foot_idx == -1:
                forces.append(0.0)
                continue
            foot_pos = self.data.xpos[foot_idx]
            force = max(0, 0.3 - foot_pos[2]) * 10
            forces.append(force)
        return forces
    
    def get_foot_positions(self) -> List[np.ndarray]:
        """获取足底位置"""
        positions = []
        for foot_name in ['FL_foot', 'FR_foot', 'RR_foot', 'RL_foot']:
            foot_idx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, foot_name)
            if foot_idx == -1:
                positions.append(np.zeros(3))
                continue
            positions.append(self.data.xpos[foot_idx].copy())
        return positions


class EnhancedGaitGenerator:
    """增强型步态生成器"""
    
    def __init__(self, stance_target: float = 0.25, 
                 phase_offsets: List[float] = None,
                 frequency: float = 3.0,
                 swing_height: float = 0.12,
                 step_length: float = 0.25):
        self.stance_target = stance_target
        self.phase_offsets = phase_offsets or [0, 0.5, 0.5, 0]
        self.phase = 0.0
        self.frequency = frequency
        self.swing_height = swing_height
        self.step_length = step_length
        
    def reset(self):
        self.phase = 0.0
    
    def update(self, dt: float):
        """更新步态相位"""
        self.phase += self.frequency * dt
        if self.phase >= 1.0:
            self.phase -= 1.0
    
    def get_leg_target(self, leg_idx: int, dt: float = 0.002) -> np.ndarray:
        """获取单腿目标关节角"""
        self.update(dt)
        
        leg_phase = (self.phase + self.phase_offsets[leg_idx]) % 1.0
        
        # 摆动相和支撑相
        if leg_phase < 0.5:
            # 摆动相 - 抬腿前摆
            swing_progress = leg_phase / 0.5
            hip_angle = self.step_length * np.sin(swing_progress * np.pi)
            knee_angle = self.swing_height * np.sin(swing_progress * np.pi)
            ankle_angle = -0.1
        else:
            # 支撑相 - 落地后蹬
            stance_progress = (leg_phase - 0.5) / 0.5
            hip_angle = -self.step_length * 0.3 * stance_progress
            knee_angle = 0.0
            ankle_angle = 0.05
        
        # 转换为关节角（简化版）
        joint_angles = np.array([
            hip_angle,   # hip_pitch
            0.0,         # hip_roll
            knee_angle,  # knee
            ankle_angle  # ankle
        ])
        
        return joint_angles


class ObstacleAvoidancePlanner:
    """避障路径规划器"""
    
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.safe_distance = 0.5  # 安全距离
        self.avoidance_gain = 2.0  # 避障增益
        
    def compute_avoidance_force(self, robot_pos: np.ndarray, 
                                obstacles: List[DynamicObstacle]) -> np.ndarray:
        """计算避障力"""
        avoidance_force = np.zeros(3)
        
        for obs in obstacles:
            if not obs.active:
                continue
                
            body_idx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, obs.name)
            if body_idx == -1:
                continue
                
            obs_pos = self.data.xpos[body_idx]
            diff = robot_pos - obs_pos
            distance = np.linalg.norm(diff)
            
            if distance < self.safe_distance and distance > 0.01:
                # 距离越近，避障力越大
                magnitude = self.avoidance_gain * (1.0 / distance - 1.0 / self.safe_distance)
                avoidance_force += magnitude * (diff / distance)
        
        return avoidance_force
    
    def get_safest_direction(self, robot_pos: np.ndarray,
                             obstacles: List[DynamicObstacle],
                             target_pos: np.ndarray) -> np.ndarray:
        """获取最安全的移动方向"""
        # 目标方向
        to_target = target_pos - robot_pos
        to_target_norm = np.linalg.norm(to_target)
        if to_target_norm > 0.01:
            to_target = to_target / to_target_norm
        
        # 避障力
        avoidance = self.compute_avoidance_force(robot_pos, obstacles)
        
        # 合成方向
        direction = to_target + avoidance
        direction_norm = np.linalg.norm(direction)
        if direction_norm > 0.01:
            direction = direction / direction_norm
        
        return direction


class HUDDataCollector:
    """HUD数据收集器"""
    
    def __init__(self, controller: EnhancedZMPController, 
                 terrain_adaptor: TerrainAdaptor = None):
        self.controller = controller
        self.terrain_adaptor = terrain_adaptor
        self.data_history: List[HUDData] = []
        
    def collect(self, timestamp: float, task_name: str,
               obstacle_distance: float = 0.0) -> HUDData:
        """收集当前帧的HUD数据"""
        # 获取机器人状态
        body_pos = self.controller.data.xpos[self.controller.base_idx].copy()
        body_vel = self.controller.data.cvel[self.controller.base_idx].copy()
        
        # 获取足底力
        foot_forces = self.controller.get_foot_forces()
        
        # 获取关节角度（简化）
        joint_angles = {}
        joint_names = ['FL_hip', 'FL_knee', 'FR_hip', 'FR_knee',
                       'RR_hip', 'RR_knee', 'RL_hip', 'RL_knee']
        for i, name in enumerate(joint_names):
            joint_id = mujoco.mj_name2id(self.controller.model, 
                                         mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id != -1:
                qpos_idx = self.controller.model.jnt_qposadr[joint_id]
                joint_angles[name] = float(self.controller.data.qpos[qpos_idx])
        
        # 计算能量消耗（简化版）
        energy = sum(abs(f) for f in foot_forces) * 0.1
        
        # 计算ZMP
        foot_positions = self.controller.get_foot_positions()
        zmp = self.controller.compute_zmp(foot_positions, foot_forces)
        
        # 获取地形坡度
        terrain_slope = 0.0
        if self.terrain_adaptor:
            slope_x, slope_y = self.terrain_adaptor.get_terrain_slope(body_pos[0], body_pos[1])
            terrain_slope = np.sqrt(slope_x**2 + slope_y**2)
        
        hud_data = HUDData(
            timestamp=timestamp,
            body_pos=body_pos,
            body_vel=body_vel,
            foot_forces=foot_forces,
            joint_angles=joint_angles,
            energy_consumption=energy,
            zmp_position=zmp,
            task_name=task_name,
            obstacle_distance=obstacle_distance,
            terrain_slope=terrain_slope
        )
        
        self.data_history.append(hud_data)
        return hud_data
    
    def save_to_json(self, filepath: str):
        """保存HUD数据到JSON"""
        data_list = []
        for hud in self.data_history:
            data_list.append({
                'timestamp': hud.timestamp,
                'body_pos': hud.body_pos.tolist(),
                'body_vel': hud.body_vel.tolist(),
                'foot_forces': hud.foot_forces,
                'joint_angles': hud.joint_angles,
                'energy_consumption': hud.energy_consumption,
                'zmp_position': hud.zmp_position.tolist(),
                'task_name': hud.task_name,
                'obstacle_distance': hud.obstacle_distance,
                'terrain_slope': hud.terrain_slope
            })
        
        with open(filepath, 'w') as f:
            json.dump(data_list, f, indent=2)


class AegisEnhancedController:
    """Aegis增强型主控制器"""
    
    def __init__(self, model, data):
        self.model = model
        self.data = data
        
        # 找到base body索引
        self.base_idx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'base')
        
        # 初始化各模块
        self.zmp_controller = EnhancedZMPController(model, data, self.base_idx)
        self.gait_generator = EnhancedGaitGenerator()
        self.terrain_adaptor = TerrainAdaptor(model, data)
        self.obstacle_planner = ObstacleAvoidancePlanner(model, data)
        self.hud_collector = HUDDataCollector(self.zmp_controller, self.terrain_adaptor)
        
        # 动态障碍物列表
        self.obstacles: List[DynamicObstacle] = []
        
        # 关节名称映射
        self.joint_names = [
            'FL_hip', 'FL_knee',
            'FR_hip', 'FR_knee', 
            'RR_hip', 'RR_knee',
            'RL_hip', 'RL_knee'
        ]
        
    def add_obstacle(self, name: str, pos: np.ndarray, 
                    size: float = 0.3, velocity: np.ndarray = None):
        """添加动态障碍物"""
        obs = DynamicObstacle(self.model, self.data, name, pos, size, velocity)
        self.obstacles.append(obs)
        return obs
    
    def clear_obstacles(self):
        """清除所有障碍物"""
        self.obstacles.clear()
        
    def set_gait_params(self, frequency: float = 3.0,
                       swing_height: float = 0.12,
                       step_length: float = 0.25):
        """设置步态参数"""
        self.gait_generator.frequency = frequency
        self.gait_generator.swing_height = swing_height
        self.gait_generator.step_length = step_length
        
    def compute_control(self, target_pos: np.ndarray = None,
                       dt: float = 0.002) -> np.ndarray:
        """计算控制输出"""
        # 获取当前状态
        robot_pos = self.data.xpos[self.base_idx]
        
        # 更新障碍物
        for obs in self.obstacles:
            obs.update(dt, robot_pos)
        
        # 计算避障力
        avoidance_force = np.zeros(3)
        min_obstacle_dist = float('inf')
        if target_pos is not None and len(self.obstacles) > 0:
            avoidance_force = self.obstacle_planner.compute_avoidance_force(
                robot_pos, self.obstacles
            )
            # 计算最近障碍物距离
            for obs in self.obstacles:
                if obs.active:
                    body_idx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, obs.name)
                    if body_idx != -1:
                        obs_pos = self.data.xpos[body_idx]
                        dist = np.linalg.norm(robot_pos[:2] - obs_pos[:2])
                        min_obstacle_dist = min(min_obstacle_dist, dist)
        
        # 获取地形信息
        terrain_slope = self.terrain_adaptor.get_terrain_slope(robot_pos[0], robot_pos[1])
        
        # 生成步态
        self.gait_generator.update(dt)
        base_targets = []
        for i in range(4):
            target = self.gait_generator.get_leg_target(i, dt)
            base_targets.append(target)
        
        # 地形适应
        adapted_targets = []
        for i, target in enumerate(base_targets):
            adapted = self.terrain_adaptor.adapt_joint_angles(
                target, self.zmp_controller.get_foot_positions(), terrain_slope
            )
            adapted_targets.append(adapted)
        
        # ZMP平衡修正
        foot_forces = self.zmp_controller.get_foot_forces()
        foot_positions = self.zmp_controller.get_foot_positions()
        zmp = self.zmp_controller.compute_zmp(foot_positions, foot_forces)
        balance_torque = self.zmp_controller.compute_balance_torque(zmp)
        
        # 合并所有控制信号
        control_output = np.zeros(8)
        for i in range(4):
            control_output[i*2:i*2+2] = adapted_targets[i][:2]
        
        # 添加避障修正
        if np.linalg.norm(avoidance_force) > 0.01:
            control_output[:2] += avoidance_force[:2] * 0.1
        
        return control_output
    
    def collect_hud_data(self, timestamp: float, task_name: str) -> HUDData:
        """收集HUD数据"""
        robot_pos = self.data.xpos[self.base_idx]
        min_dist = float('inf')
        for obs in self.obstacles:
            if obs.active:
                body_idx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, obs.name)
                if body_idx != -1:
                    obs_pos = self.data.xpos[body_idx]
                    dist = np.linalg.norm(robot_pos[:2] - obs_pos[:2])
                    min_dist = min(min_dist, dist)
        
        return self.hud_collector.collect(timestamp, task_name, min_dist)
    
    def save_hud_data(self, filepath: str):
        """保存所有HUD数据"""
        self.hud_collector.save_to_json(filepath)


def create_enhanced_controller(model, data) -> AegisEnhancedController:
    """创建增强型控制器"""
    return AegisEnhancedController(model, data)

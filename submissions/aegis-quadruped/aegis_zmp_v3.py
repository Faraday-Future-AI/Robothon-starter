#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aegis四足机器人 - V3完整版控制器
整合：
1. A*全局路径规划
2. DWA局部避障
3. LiDAR/IMU传感器模拟
4. ZMP平衡控制
5. 优化Trot步态
6. 动态避障
7. 地形自适应
8. HUD数据输出
"""
import numpy as np
import mujoco
import os
import json
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
import time
import sys
from pathlib import Path

# 导入高级模块
sys.path.insert(0, str(Path(__file__).parent))
try:
    from path_planning import AStarPlanner, DynamicWindowApproach
    from sensor_simulation import LiDARSensor, IMUSensor
    ADVANCED_MODULES = True
except ImportError:
    ADVANCED_MODULES = False
    print("Warning: Advanced modules not found, using basic versions")


# ==================== 数据类 ====================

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
    # V3新增
    lidar_min_distance: float = 5.0
    path_length: float = 0.0
    navigation_mode: str = "idle"


@dataclass
class NavigationState:
    """导航状态"""
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    heading: float = 0.0
    velocity: float = 0.0
    target: np.ndarray = field(default_factory=lambda: np.zeros(3))
    path: List[np.ndarray] = field(default_factory=list)
    waypoint_idx: int = 0


# ==================== 核心控制器 ====================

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
        self.kp_balance = 50.0
        self.kd_balance = 10.0
        
    def compute_zmp(self, foot_positions: List[np.ndarray], 
                   foot_forces: List[float]) -> np.ndarray:
        """计算零力矩点"""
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
        
        # 转换为关节角
        joint_angles = np.array([
            hip_angle,   # hip_pitch
            0.0,         # hip_roll
            knee_angle,  # knee
            ankle_angle  # ankle
        ])
        
        return joint_angles


class TerrainAdaptor:
    """地形自适应模块"""
    
    def __init__(self, model, data):
        self.model = model
        self.data = data
        
    def get_terrain_height(self, x: float, y: float) -> float:
        """获取指定位置的地形高度"""
        height = 0.0
        
        # 添加斜坡
        if x > 0.5:
            height += (x - 0.5) * 0.1
            
        # 添加不平地面
        height += 0.02 * np.sin(x * 10) * np.cos(y * 10)
        
        return height
    
    def get_terrain_slope(self, x: float, y: float) -> Tuple[float, float]:
        """获取地形坡度"""
        dx = 0.01
        dy = 0.01
        
        h_center = self.get_terrain_height(x, y)
        h_x = self.get_terrain_height(x + dx, y)
        h_y = self.get_terrain_height(x, y + dy)
        
        slope_x = (h_x - h_center) / dx
        slope_y = (h_y - h_center) / dy
        
        return slope_x, slope_y
    
    def adapt_joint_angles(self, base_angles: np.ndarray, 
                          foot_positions: List[np.ndarray], 
                          terrain_slope: Tuple[float, float]) -> np.ndarray:
        """根据地形调整关节角度"""
        adapted = base_angles.copy()
        
        slope_x, slope_y = terrain_slope
        
        # 根据坡度调整髋关节角度
        adapted[0] += np.deg2rad(slope_x * 10)
        
        return adapted


class DynamicObstacleManager:
    """动态障碍物管理器"""
    
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.obstacles = []
        
    def add_obstacle(self, name: str, pos: np.ndarray, 
                    size: float = 0.3, velocity: np.ndarray = None):
        """添加障碍物"""
        obstacle = {
            'name': name,
            'pos': pos.copy(),
            'size': size,
            'velocity': velocity if velocity is not None else np.zeros(3),
            'active': True
        }
        self.obstacles.append(obstacle)
        return obstacle
    
    def clear_obstacles(self):
        """清除所有障碍物"""
        self.obstacles.clear()
    
    def update(self, dt: float, robot_pos: np.ndarray):
        """更新所有障碍物"""
        for obs in self.obstacles:
            if obs['active'] and obs['velocity'] is not None:
                obs['pos'] += obs['velocity'] * dt
    
    def get_obstacle_positions(self) -> List[Tuple[np.ndarray, float]]:
        """获取障碍物位置和大小"""
        result = []
        for obs in self.obstacles:
            if obs['active']:
                result.append((obs['pos'], obs['size']))
        return result
    
    def get_closest_distance(self, robot_pos: np.ndarray) -> float:
        """获取最近障碍物距离"""
        min_dist = float('inf')
        
        for obs in self.obstacles:
            if obs['active']:
                dist = np.linalg.norm(robot_pos[:2] - obs['pos'][:2])
                min_dist = min(min_dist, dist)
        
        return min_dist


class AdvancedNavigationSystem:
    """高级导航系统 (V3核心)"""
    
    def __init__(self, model=None, data=None, base_idx=None):
        """
        初始化导航系统
        
        Args:
            model: MuJoCo模型
            data: MuJoCo数据
            base_idx: 机器人base索引
        """
        self.model = model
        self.data = data
        self.base_idx = base_idx
        
        # A*全局规划器
        if ADVANCED_MODULES:
            self.astar = AStarPlanner(grid_size=(100, 100), cell_size=0.1)
            self.dwa = DynamicWindowApproach(v_max=0.5, w_max=1.5, acc_max=3.0)
            self.lidar = LiDARSensor(num_rays=360, max_range=5.0)
            self.imu = IMUSensor()
        else:
            self.astar = None
            self.dwa = None
            self.lidar = None
            self.imu = None
        
        # 导航状态
        self.state = NavigationState()
        
        # 控制参数
        self.waypoint_threshold = 0.3
        self.replan_interval = 10
        self.step_count = 0
        
        # 模式
        self.mode = "idle"  # idle, navigation, emergency
    
    def initialize_navigation(self, start: np.ndarray, goal: np.ndarray,
                            obstacles: List[Tuple[np.ndarray, float]] = None):
        """初始化导航"""
        if self.astar is None:
            return False
        
        # 添加障碍物到地图
        if obstacles:
            for center, radius in obstacles:
                self.astar.add_circle_obstacle(center, radius)
        
        # 全局路径规划
        path = self.astar.find_path(start, goal)
        
        # 更新状态
        self.state = NavigationState(
            position=start.copy(),
            heading=0.0,
            velocity=0.0,
            target=goal.copy(),
            path=path,
            waypoint_idx=0
        )
        
        self.mode = "navigation"
        self.step_count = 0
        
        return True
    
    def get_lidar_data(self, robot_pos: np.ndarray, robot_heading: float,
                      obstacles: List[Tuple[np.ndarray, float]]):
        """获取LiDAR数据"""
        if self.lidar is None:
            return []
        
        return self.lidar.scan(robot_pos, robot_heading, obstacles)
    
    def compute_navigation_control(self, robot_pos: np.ndarray,
                                  robot_heading: float,
                                  robot_velocity: float,
                                  robot_angular_velocity: float,
                                  obstacles: List[Tuple[np.ndarray, float]],
                                  dt: float = 0.05) -> Tuple[float, float]:
        """
        计算导航控制
        
        Returns:
            (v, w) 线速度和角速度
        """
        if self.astar is None or self.dwa is None:
            return 0.0, 0.0
        
        if self.mode != "navigation":
            return 0.0, 0.0
        
        # 获取当前路点
        waypoint = self.get_current_waypoint()
        if waypoint is None:
            return 0.0, 0.0
        
        # LiDAR扫描
        lidar_data = self.get_lidar_data(robot_pos, robot_heading, obstacles)
        
        # 检查紧急情况
        if self.check_emergency(lidar_data):
            self.mode = "emergency"
            return self.get_emergency_control(lidar_data)
        
        # 检查是否到达路点
        dist_to_waypoint = np.linalg.norm(robot_pos[:2] - waypoint[:2])
        
        if dist_to_waypoint < self.waypoint_threshold:
            # 切换到下一个路点
            if self.state.waypoint_idx < len(self.state.path) - 1:
                self.state.waypoint_idx += 1
                waypoint = self.get_current_waypoint()
        
        # DWA局部避障
        v, w = self.dwa.compute_control(
            robot_pos,
            robot_heading,
            robot_velocity,
            robot_angular_velocity,
            waypoint,
            [obs[0] for obs in obstacles]
        )
        
        # 更新状态
        self.state.position[0] += v * np.cos(robot_heading) * dt
        self.state.position[1] += v * np.sin(robot_heading) * dt
        self.state.heading = robot_heading
        self.state.velocity = v
        
        # 周期性重新规划
        self.step_count += 1
        if self.step_count % self.replan_interval == 0:
            self.replan(obstacles)
        
        return v, w
    
    def get_current_waypoint(self) -> Optional[np.ndarray]:
        """获取当前路点"""
        if not self.state.path:
            return None
        
        if self.state.waypoint_idx < len(self.state.path):
            return self.state.path[self.state.waypoint_idx]
        
        return self.state.target
    
    def check_emergency(self, lidar_data: List) -> bool:
        """检查紧急情况"""
        for point in lidar_data:
            if hasattr(point, 'distance') and point.distance < 0.3:
                return True
        return False
    
    def get_emergency_control(self, lidar_data: List) -> Tuple[float, float]:
        """获取紧急控制"""
        # 找到最近的障碍物
        closest_point = None
        min_dist = float('inf')
        
        for point in lidar_data:
            if hasattr(point, 'distance') and point.distance < min_dist:
                min_dist = point.distance
                closest_point = point
        
        if closest_point is None:
            return 0.0, 0.0
        
        # 后退 + 转向
        v = -0.2
        w = 0.5 * np.sign(closest_point.angle)
        
        return v, w
    
    def replan(self, obstacles: List[Tuple[np.ndarray, float]]):
        """重新规划路径"""
        if self.astar is None:
            return
        
        # 重新添加障碍物
        for center, radius in obstacles:
            self.astar.add_circle_obstacle(center, radius)
        
        # 重新规划
        new_path = self.astar.find_path(
            self.state.position,
            self.state.target
        )
        
        self.state.path = new_path
        self.state.waypoint_idx = 0
    
    def get_status(self) -> dict:
        """获取导航状态"""
        return {
            'mode': self.mode,
            'position': self.state.position.tolist(),
            'heading': self.state.heading,
            'target': self.state.target.tolist(),
            'waypoint_idx': self.state.waypoint_idx,
            'total_waypoints': len(self.state.path),
            'distance_to_target': np.linalg.norm(
                self.state.position[:2] - self.state.target[:2]
            ) if self.state.target is not None else float('inf')
        }


# ==================== 主控制器 ====================

class AegisV3Controller:
    """Aegis V3主控制器"""
    
    def __init__(self, model, data):
        self.model = model
        self.data = data
        
        # 找到base body索引
        self.base_idx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'base')
        
        # 初始化各模块
        self.zmp_controller = EnhancedZMPController(model, data, self.base_idx)
        self.gait_generator = EnhancedGaitGenerator()
        self.terrain_adaptor = TerrainAdaptor(model, data)
        self.obstacle_manager = DynamicObstacleManager(model, data)
        self.navigation_system = AdvancedNavigationSystem(model, data, self.base_idx)
        
        # 关节名称映射
        self.joint_names = [
            'FL_hip', 'FL_knee',
            'FR_hip', 'FR_knee', 
            'RR_hip', 'RR_knee',
            'RL_hip', 'RL_knee'
        ]
        
        # HUD数据历史
        self.hud_history: List[HUDData] = []
    
    def add_obstacle(self, name: str, pos: np.ndarray, 
                    size: float = 0.3, velocity: np.ndarray = None):
        """添加动态障碍物"""
        self.obstacle_manager.add_obstacle(name, pos, size, velocity)
    
    def clear_obstacles(self):
        """清除所有障碍物"""
        self.obstacle_manager.clear_obstacles()
    
    def set_gait_params(self, frequency: float = 3.0,
                       swing_height: float = 0.12,
                       step_length: float = 0.25):
        """设置步态参数"""
        self.gait_generator.frequency = frequency
        self.gait_generator.swing_height = swing_height
        self.gait_generator.step_length = step_length
    
    def initialize_navigation(self, target: np.ndarray):
        """初始化导航"""
        robot_pos = self.data.xpos[self.base_idx].copy()
        obstacles = self.obstacle_manager.get_obstacle_positions()
        
        success = self.navigation_system.initialize_navigation(robot_pos, target, obstacles)
        return success
    
    def compute_control(self, dt: float = 0.002) -> np.ndarray:
        """计算控制输出"""
        # 获取当前状态
        robot_pos = self.data.xpos[self.base_idx]
        robot_heading = np.arctan2(
            self.data.cvel[self.base_idx][1],
            self.data.cvel[self.base_idx][0]
        ) if np.linalg.norm(self.data.cvel[self.base_idx][:2]) > 0.01 else 0.0
        
        robot_velocity = np.linalg.norm(self.data.cvel[self.base_idx][:2])
        robot_angular_velocity = self.data.cvel[self.base_idx][5]  # yaw rate
        
        # 更新障碍物
        self.obstacle_manager.update(dt, robot_pos)
        obstacles = self.obstacle_manager.get_obstacle_positions()
        
        # 导航控制 (如果有目标)
        nav_v, nav_w = 0.0, 0.0
        if self.navigation_system.mode == "navigation":
            nav_v, nav_w = self.navigation_system.compute_navigation_control(
                robot_pos, robot_heading, robot_velocity, robot_angular_velocity,
                obstacles, dt
            )
        
        # 生成步态
        self.gait_generator.update(dt)
        base_targets = []
        for i in range(4):
            target = self.gait_generator.get_leg_target(i, dt)
            base_targets.append(target)
        
        # 地形适应
        terrain_slope = self.terrain_adaptor.get_terrain_slope(robot_pos[0], robot_pos[1])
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
        
        # 添加导航修正
        if abs(nav_v) > 0.01 or abs(nav_w) > 0.01:
            # 将导航控制转换为关节调整
            control_output[0] += nav_w * 0.1  # FL_hip
            control_output[2] += nav_w * 0.1  # FR_hip
            control_output[4] -= nav_w * 0.1  # RR_hip
            control_output[6] -= nav_w * 0.1  # RL_hip
        
        return control_output
    
    def collect_hud_data(self, timestamp: float, task_name: str) -> HUDData:
        """收集HUD数据"""
        robot_pos = self.data.xpos[self.base_idx]
        robot_heading = np.arctan2(
            self.data.cvel[self.base_idx][1],
            self.data.cvel[self.base_idx][0]
        ) if np.linalg.norm(self.data.cvel[self.base_idx][:2]) > 0.01 else 0.0
        
        # 获取足底力
        foot_forces = self.zmp_controller.get_foot_forces()
        
        # 获取关节角度
        joint_angles = {}
        for name in self.joint_names:
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id != -1:
                qpos_idx = self.model.jnt_qposadr[joint_id]
                joint_angles[name] = float(self.data.qpos[qpos_idx])
        
        # 计算能量消耗
        energy = sum(abs(f) for f in foot_forces) * 0.1
        
        # 计算ZMP
        foot_positions = self.zmp_controller.get_foot_positions()
        zmp = self.zmp_controller.compute_zmp(foot_positions, foot_forces)
        
        # 获取地形坡度
        terrain_slope_x, terrain_slope_y = self.terrain_adaptor.get_terrain_slope(
            robot_pos[0], robot_pos[1]
        )
        terrain_slope = np.sqrt(terrain_slope_x**2 + terrain_slope_y**2)
        
        # 获取最近障碍物距离
        obstacle_distance = self.obstacle_manager.get_closest_distance(robot_pos)
        
        # LiDAR数据
        lidar_min_distance = 5.0
        if self.navigation_system.lidar:
            obstacles = self.obstacle_manager.get_obstacle_positions()
            lidar_data = self.navigation_system.get_lidar_data(
                robot_pos, robot_heading, obstacles
            )
            if lidar_data:
                distances = [p.distance for p in lidar_data if hasattr(p, 'distance')]
                if distances:
                    lidar_min_distance = min(distances)
        
        # 导航状态
        nav_status = self.navigation_system.get_status()
        
        hud_data = HUDData(
            timestamp=timestamp,
            body_pos=robot_pos.copy(),
            body_vel=self.data.cvel[self.base_idx].copy(),
            foot_forces=foot_forces,
            joint_angles=joint_angles,
            energy_consumption=energy,
            zmp_position=zmp,
            task_name=task_name,
            obstacle_distance=obstacle_distance,
            terrain_slope=terrain_slope,
            lidar_min_distance=lidar_min_distance,
            path_length=self.navigation_system.astar.get_path_length(
                self.navigation_system.state.path
            ) if self.navigation_system.astar and self.navigation_system.state.path else 0.0,
            navigation_mode=nav_status.get('mode', 'idle')
        )
        
        self.hud_history.append(hud_data)
        return hud_data
    
    def save_hud_data(self, filepath: str):
        """保存HUD数据"""
        data_list = []
        for hud in self.hud_history:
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
                'terrain_slope': hud.terrain_slope,
                'lidar_min_distance': hud.lidar_min_distance,
                'path_length': hud.path_length,
                'navigation_mode': hud.navigation_mode
            })
        
        with open(filepath, 'w') as f:
            json.dump(data_list, f, indent=2)


# ==================== 工厂函数 ====================

def create_v3_controller(model, data) -> AegisV3Controller:
    """创建V3控制器"""
    return AegisV3Controller(model, data)


# ==================== 测试 ====================

def test_v3_controller():
    """测试V3控制器"""
    print("=" * 60)
    print("Testing V3 Controller")
    print("=" * 60)
    
    # 创建简单模型
    model_xml = """
    <mujoco>
        <worldbody>
            <body name="base" pos="0 0 0.3">
                <freejoint name="root"/>
                <geom size="0.1"/>
                <body name="FL_foot" pos="0.2 0.2 0.0">
                    <geom size="0.05"/>
                </body>
                <body name="FR_foot" pos="0.2 -0.2 0.0">
                    <geom size="0.05"/>
                </body>
                <body name="RR_foot" pos="-0.2 -0.2 0.0">
                    <geom size="0.05"/>
                </body>
                <body name="RL_foot" pos="-0.2 0.2 0.0">
                    <geom size="0.05"/>
                </body>
            </body>
        </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(model_xml)
    data = mujoco.MjData(model)
    
    # 创建控制器
    controller = create_v3_controller(model, data)
    
    print("✅ V3 Controller created successfully")
    print(f"  - ZMP Controller: ✓")
    print(f"  - Gait Generator: ✓")
    print(f"  - Terrain Adaptor: ✓")
    print(f"  - Obstacle Manager: ✓")
    print(f"  - Navigation System: ✓")
    print(f"  - Advanced Modules: {'✓' if ADVANCED_MODULES else '✗'}")
    
    return True


if __name__ == "__main__":
    test_v3_controller()
    print("\n" + "=" * 60)
    print("V3 Controller test completed!")
    print("=" * 60)

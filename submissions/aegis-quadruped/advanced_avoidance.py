#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高级避障控制器
整合A*全局规划 + DWA局部避障 + LiDAR感知
"""
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
import sys
from pathlib import Path

# 添加当前目录
sys.path.insert(0, str(Path(__file__).parent))

try:
    from path_planning import AStarPlanner, DynamicWindowApproach
    from sensor_simulation import LiDARSensor, IMUSensor, SensorFusion
except ImportError:
    print("Warning: Optional modules not found")


@dataclass
class NavigationState:
    """导航状态"""
    position: np.ndarray
    heading: float
    velocity: float
    angular_velocity: float
    target: np.ndarray
    path: List[np.ndarray]
    current_waypoint_idx: int


class AdvancedObstacleAvoidance:
    """高级避障系统"""
    
    def __init__(self, robot_radius: float = 0.3):
        """
        初始化
        
        Args:
            robot_radius: 机器人碰撞半径
        """
        self.robot_radius = robot_radius
        
        # 全局规划器
        self.global_planner = AStarPlanner(grid_size=(100, 100), cell_size=0.1)
        
        # 局部避障器
        self.local_planner = DynamicWindowApproach(
            v_max=0.5, w_max=1.5, acc_max=3.0, dt=0.05
        )
        
        # 传感器
        self.lidar = LiDARSensor(num_rays=360, max_range=5.0)
        self.imu = IMUSensor()
        
        # 状态
        self.state: Optional[NavigationState] = None
        
        # 参数
        self.waypoint_threshold = 0.3  # 到达路点的阈值
        self.replan_interval = 10       # 重新规划间隔 (步数)
        self.step_count = 0
    
    def initialize(self, start: np.ndarray, goal: np.ndarray,
                  obstacles: List[Tuple[np.ndarray, float]]):
        """
        初始化导航
        
        Args:
            start: 起点 [x, y, z]
            goal: 终点 [x, y, z]
            obstacles: 障碍物列表 [(center, radius), ...]
        """
        # 添加障碍物到全局地图
        for center, radius in obstacles:
            self.global_planner.add_circle_obstacle(center, radius)
        
        # 全局路径规划
        path = self.global_planner.find_path(start, goal)
        
        # 初始化状态
        self.state = NavigationState(
            position=start.copy(),
            heading=0.0,
            velocity=0.0,
            angular_velocity=0.0,
            target=goal.copy(),
            path=path,
            current_waypoint_idx=0
        )
        
        self.step_count = 0
        
        print(f"Navigation initialized:")
        print(f"  Start: {start}")
        print(f"  Goal: {goal}")
        print(f"  Path length: {self.global_planner.get_path_length(path):.2f}m")
        print(f"  Waypoints: {len(path)}")
    
    def get_current_waypoint(self) -> Optional[np.ndarray]:
        """获取当前路点"""
        if self.state is None or not self.state.path:
            return None
        
        if self.state.current_waypoint_idx < len(self.state.path):
            return self.state.path[self.state.current_waypoint_idx]
        
        return self.state.target
    
    def update(self, obstacles: List[Tuple[np.ndarray, float]],
              dt: float = 0.05) -> Tuple[float, float]:
        """
        更新导航状态
        
        Args:
            obstacles: 当前障碍物列表
            dt: 时间步长
        
        Returns:
            (v, w) 控制指令
        """
        if self.state is None:
            return 0.0, 0.0
        
        # 获取当前路点
        waypoint = self.get_current_waypoint()
        if waypoint is None:
            return 0.0, 0.0
        
        # LiDAR扫描
        lidar_data = self.lidar.scan(
            self.state.position,
            self.state.heading,
            obstacles
        )
        
        # 检查是否到达路点
        dist_to_waypoint = np.linalg.norm(self.state.position[:2] - waypoint[:2])
        
        if dist_to_waypoint < self.waypoint_threshold:
            # 到达路点，切换到下一个
            if self.state.current_waypoint_idx < len(self.state.path) - 1:
                self.state.current_waypoint_idx += 1
                waypoint = self.get_current_waypoint()
        
        # 局部避障 (DWA)
        v, w = self.local_planner.compute_control(
            self.state.position,
            self.state.heading,
            self.state.velocity,
            self.state.angular_velocity,
            waypoint,
            [obs[0] for obs in obstacles]
        )
        
        # 更新状态
        self.state.position[0] += v * np.cos(self.state.heading) * dt
        self.state.position[1] += v * np.sin(self.state.heading) * dt
        self.state.heading += w * dt
        self.state.velocity = v
        self.state.angular_velocity = w
        
        # 周期性重新规划
        self.step_count += 1
        if self.step_count % self.replan_interval == 0:
            self._replan(obstacles)
        
        return v, w
    
    def _replan(self, obstacles: List[Tuple[np.ndarray, float]]):
        """重新规划路径"""
        if self.state is None:
            return
        
        # 重新添加障碍物
        for center, radius in obstacles:
            self.global_planner.add_circle_obstacle(center, radius)
        
        # 重新规划
        new_path = self.global_planner.find_path(
            self.state.position,
            self.state.target
        )
        
        # 更新路径
        self.state.path = new_path
        self.state.current_waypoint_idx = 0
    
    def get_status(self) -> dict:
        """获取导航状态"""
        if self.state is None:
            return {}
        
        return {
            'position': self.state.position.tolist(),
            'heading': self.state.heading,
            'velocity': self.state.velocity,
            'target': self.state.target.tolist(),
            'waypoint_idx': self.state.current_waypoint_idx,
            'total_waypoints': len(self.state.path),
            'distance_to_target': np.linalg.norm(
                self.state.position[:2] - self.state.target[:2]
            )
        }


class TaskBasedNavigator:
    """基于任务的导航器"""
    
    def __init__(self):
        """初始化"""
        self.obstacle_avoidance = AdvancedObstacleAvoidance()
        
        # 任务定义
        self.tasks = [
            {"name": "Navigate to ramp", "goal": np.array([2.0, 0.0, 0.0])},
            {"name": "Climb ramp", "goal": np.array([4.0, 0.0, 0.25])},
            {"name": "Descend ramp", "goal": np.array([6.0, 0.0, 0.0])},
            {"name": "Climb stairs", "goal": np.array([9.0, -0.5, 0.20])},
            {"name": "Navigate maze", "goal": np.array([13.0, 0.0, 0.0])},
            {"name": "Avoid obstacles", "goal": np.array([17.0, 0.0, 0.0])},
            {"name": "Reach target", "goal": np.array([21.0, 0.0, 0.0])},
            {"name": "Final goal", "goal": np.array([23.0, 0.0, 0.0])},
        ]
        
        self.current_task_idx = 0
        self.initialized = False
    
    def initialize(self, start: np.ndarray, 
                  obstacles: List[Tuple[np.ndarray, float]]):
        """初始化第一个任务"""
        if self.tasks:
            goal = self.tasks[0]["goal"]
            self.obstacle_avoidance.initialize(start, goal, obstacles)
            self.initialized = True
    
    def update(self, obstacles: List[Tuple[np.ndarray, float]],
              dt: float = 0.05) -> Tuple[float, float, str]:
        """
        更新
        
        Returns:
            (v, w, task_name)
        """
        if not self.initialized:
            return 0.0, 0.0, "Not initialized"
        
        # 检查是否到达当前任务目标
        status = self.obstacle_avoidance.get_status()
        if status.get('distance_to_target', float('inf')) < 0.5:
            # 切换到下一个任务
            if self.current_task_idx < len(self.tasks) - 1:
                self.current_task_idx += 1
                next_task = self.tasks[self.current_task_idx]
                
                # 重新初始化
                self.obstacle_avoidance.initialize(
                    status['position'],
                    next_task['goal'],
                    obstacles
                )
        
        # 更新导航
        v, w = self.obstacle_avoidance.update(obstacles, dt)
        
        task_name = self.tasks[self.current_task_idx]["name"]
        
        return v, w, task_name
    
    def get_current_task(self) -> dict:
        """获取当前任务"""
        if self.tasks and self.current_task_idx < len(self.tasks):
            return self.tasks[self.current_task_idx]
        return {}


class ReactiveAvoidance:
    """反应式避障 (紧急避障)"""
    
    def __init__(self, safety_distance: float = 0.5,
                 emergency_distance: float = 0.3):
        """
        初始化
        
        Args:
            safety_distance: 安全距离
            emergency_distance: 紧急距离
        """
        self.safety_distance = safety_distance
        self.emergency_distance = emergency_distance
        
        # 状态
        self.emergency_mode = False
        self.backup_direction = 0.0
    
    def check_emergency(self, lidar_data: List) -> bool:
        """检查是否需要紧急避障"""
        for point in lidar_data:
            if point.distance < self.emergency_distance:
                self.emergency_mode = True
                self.backup_direction = point.angle + np.pi  # 背离障碍物
                return True
        
        self.emergency_mode = False
        return False
    
    def get_emergency_control(self, lidar_data: List) -> Tuple[float, float]:
        """获取紧急控制"""
        if not self.emergency_mode:
            return 0.0, 0.0
        
        # 后退 + 转向
        v = -0.2  # 后退
        w = 0.5 * np.sign(self.backup_direction)  # 转向
        
        return v, w
    
    def get_avoidance_force(self, lidar_data: List) -> np.ndarray:
        """计算避障力"""
        force = np.zeros(2)
        
        for point in lidar_data:
            if point.distance < self.safety_distance:
                # 力与距离成反比
                magnitude = 1.0 / max(point.distance, 0.01)
                
                # 方向：背离障碍物
                direction = np.array([-np.cos(point.angle), -np.sin(point.angle)])
                
                force += magnitude * direction
        
        return force


class AdaptiveController:
    """自适应控制器"""
    
    def __init__(self):
        """初始化"""
        self.navigator = TaskBasedNavigator()
        self.reactive = ReactiveAvoidance()
        
        # 控制模式
        self.mode = "navigation"  # navigation, reactive, hybrid
    
    def initialize(self, start: np.ndarray, goal: np.ndarray,
                  obstacles: List[Tuple[np.ndarray, float]]):
        """初始化"""
        self.navigator.initialize(start, obstacles)
    
    def update(self, lidar_data: List, obstacles: List[Tuple[np.ndarray, float]],
              dt: float = 0.05) -> Tuple[float, float, str]:
        """
        更新控制
        
        Returns:
            (v, w, mode)
        """
        # 检查紧急情况
        is_emergency = self.reactive.check_emergency(lidar_data)
        
        if is_emergency:
            # 紧急模式
            v, w = self.reactive.get_emergency_control(lidar_data)
            return v, w, "emergency"
        else:
            # 正常导航
            v, w, task_name = self.navigator.update(obstacles, dt)
            return v, w, f"nav:{task_name}"


def test_advanced_avoidance():
    """测试高级避障"""
    print("=" * 60)
    print("Testing Advanced Obstacle Avoidance")
    print("=" * 60)
    
    # 创建避障系统
    avoidance = AdvancedObstacleAvoidance()
    
    # 起点和终点
    start = np.array([0.0, 0.0, 0.0])
    goal = np.array([5.0, 0.0, 0.0])
    
    # 障碍物
    obstacles = [
        (np.array([2.0, 0.0, 0.0]), 0.3),
        (np.array([3.0, 0.5, 0.0]), 0.2),
        (np.array([3.0, -0.5, 0.0]), 0.2),
    ]
    
    # 初始化
    avoidance.initialize(start, goal, obstacles)
    
    # 模拟
    print("\nSimulating navigation...")
    for step in range(50):
        v, w = avoidance.update(obstacles)
        status = avoidance.get_status()
        
        if step % 10 == 0:
            print(f"Step {step}: pos={status['position'][:2]}, "
                  f"dist={status['distance_to_target']:.2f}m")
        
        # 检查是否到达
        if status['distance_to_target'] < 0.5:
            print(f"\nReached goal at step {step}!")
            break
    
    return True


def test_task_navigation():
    """测试任务导航"""
    print("\n" + "=" * 60)
    print("Testing Task-Based Navigation")
    print("=" * 60)
    
    navigator = TaskBasedNavigator()
    
    # 起点
    start = np.array([0.0, 0.0, 0.0])
    
    # 障碍物
    obstacles = [
        (np.array([2.0, 0.0, 0.0]), 0.3),
        (np.array([4.0, 0.5, 0.0]), 0.2),
    ]
    
    # 初始化
    navigator.initialize(start, obstacles)
    
    # 模拟
    print("\nSimulating task-based navigation...")
    for step in range(100):
        v, w, task_name = navigator.update(obstacles)
        
        if step % 20 == 0:
            print(f"Step {step}: task={task_name}")
    
    return True


if __name__ == "__main__":
    test_advanced_avoidance()
    test_task_navigation()
    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)

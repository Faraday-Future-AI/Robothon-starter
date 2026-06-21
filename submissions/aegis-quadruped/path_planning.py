#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A*路径规划算法
用于四足机器人全局路径规划
"""
import numpy as np
import heapq
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from enum import Enum


class CellType(Enum):
    """单元格类型"""
    FREE = 0
    OBSTACLE = 1
    START = 2
    GOAL = 3
    PATH = 4


@dataclass
class Node:
    """A*节点"""
    x: int
    y: int
    g_cost: float  # 从起点到当前节点的代价
    h_cost: float  # 从当前节点到终点的启发式代价
    f_cost: float  # 总代价 g + h
    parent: Optional['Node'] = None
    
    def __lt__(self, other):
        return self.f_cost < other.f_cost
    
    def __eq__(self, other):
        return self.x == other.x and self.y == other.y
    
    def __hash__(self):
        return hash((self.x, self.y))


class AStarPlanner:
    """A*路径规划器"""
    
    def __init__(self, grid_size: Tuple[int, int] = (50, 50), 
                 cell_size: float = 0.2):
        """
        初始化A*规划器
        
        Args:
            grid_size: 网格大小 (rows, cols)
            cell_size: 每个单元格的物理尺寸 (米)
        """
        self.grid_size = grid_size
        self.cell_size = cell_size
        self.grid = np.zeros(grid_size, dtype=int)
        
        # 8方向移动 (包括对角线)
        self.directions = [
            (0, 1, 1.0),    # 右
            (0, -1, 1.0),   # 左
            (1, 0, 1.0),    # 下
            (-1, 0, 1.0),   # 上
            (1, 1, 1.414),  # 右下
            (1, -1, 1.414), # 左下
            (-1, 1, 1.414), # 右上
            (-1, -1, 1.414) # 左上
        ]
    
    def world_to_grid(self, world_pos: np.ndarray) -> Tuple[int, int]:
        """世界坐标转换为网格坐标"""
        grid_x = int(world_pos[0] / self.cell_size + self.grid_size[1] // 2)
        grid_y = int(world_pos[1] / self.cell_size + self.grid_size[0] // 2)
        grid_x = max(0, min(grid_x, self.grid_size[1] - 1))
        grid_y = max(0, min(grid_y, self.grid_size[0] - 1))
        return grid_y, grid_x
    
    def grid_to_world(self, grid_pos: Tuple[int, int]) -> np.ndarray:
        """网格坐标转换为世界坐标"""
        grid_y, grid_x = grid_pos
        world_x = (grid_x - self.grid_size[1] // 2) * self.cell_size
        world_y = (grid_y - self.grid_size[0] // 2) * self.cell_size
        return np.array([world_x, world_y, 0.0])
    
    def set_obstacle(self, grid_pos: Tuple[int, int], obstacle: bool = True):
        """设置障碍物"""
        self.grid[grid_pos[0], grid_pos[1]] = CellType.OBSTACLE if obstacle else CellType.FREE
    
    def add_circle_obstacle(self, center: np.ndarray, radius: float):
        """添加圆形障碍物"""
        center_grid = self.world_to_grid(center)
        radius_cells = int(radius / self.cell_size) + 1
        
        for dy in range(-radius_cells, radius_cells + 1):
            for dx in range(-radius_cells, radius_cells + 1):
                if dx*dx + dy*dy <= radius_cells*radius_cells:
                    ny, nx = center_grid[0] + dy, center_grid[1] + dx
                    if 0 <= ny < self.grid_size[0] and 0 <= nx < self.grid_size[1]:
                        self.grid[ny, nx] = 1  # 使用1表示障碍物
    
    def add_rect_obstacle(self, center: np.ndarray, size: Tuple[float, float]):
        """添加矩形障碍物"""
        half_size = np.array([size[0]/2, size[1]/2])
        min_corner = center[:2] - half_size
        max_corner = center[:2] + half_size
        
        min_grid = self.world_to_grid(np.array([min_corner[0], min_corner[1], 0]))
        max_grid = self.world_to_grid(np.array([max_corner[0], max_corner[1], 0]))
        
        for y in range(min_grid[0], max_grid[0] + 1):
            for x in range(min_grid[1], max_grid[1] + 1):
                if 0 <= y < self.grid_size[0] and 0 <= x < self.grid_size[1]:
                    self.grid[y, x] = 1  # 使用1表示障碍物
    
    def heuristic(self, node: Node, goal: Node) -> float:
        """启发式函数 (欧几里得距离)"""
        return np.sqrt((node.x - goal.x)**2 + (node.y - goal.y)**2)
    
    def get_neighbors(self, node: Node) -> List[Node]:
        """获取相邻节点"""
        neighbors = []
        
        for dx, dy, cost in self.directions:
            new_x, new_y = node.x + dx, node.y + dy
            
            # 检查边界
            if 0 <= new_x < self.grid_size[1] and 0 <= new_y < self.grid_size[0]:
                # 检查是否是障碍物
                if self.grid[new_y, new_x] != 1:  # 1表示障碍物
                    # 对角线移动时检查是否穿过障碍物
                    if abs(dx) + abs(dy) == 2:  # 对角线
                        if (self.grid[node.y + dy, node.x] == 1 or
                            self.grid[node.y, node.x + dx] == 1):
                            continue
                    
                    neighbors.append(Node(new_x, new_y, 0, 0, 0, node))
        
        return neighbors
    
    def find_path(self, start_world: np.ndarray, goal_world: np.ndarray) -> List[np.ndarray]:
        """
        A*路径规划
        
        Args:
            start_world: 起点世界坐标 [x, y, z]
            goal_world: 终点世界坐标 [x, y, z]
        
        Returns:
            路径点列表 (世界坐标)
        """
        # 转换为网格坐标
        start_grid = self.world_to_grid(start_world)
        goal_grid = self.world_to_grid(goal_world)
        
        # 创建起始和目标节点
        start_node = Node(start_grid[1], start_grid[0], 0, 0, 0)
        goal_node = Node(goal_grid[1], goal_grid[0], 0, 0, 0)
        
        # 初始化开放列表和关闭列表
        open_list = []
        closed_set = set()
        
        # 起始节点
        start_node.h_cost = self.heuristic(start_node, goal_node)
        start_node.f_cost = start_node.h_cost
        heapq.heappush(open_list, start_node)
        
        # 用于快速查找节点
        open_dict = {start_node: start_node}
        
        while open_list:
            # 获取f_cost最小的节点
            current = heapq.heappop(open_list)
            
            # 到达目标
            if current == goal_node:
                return self._reconstruct_path(current)
            
            closed_set.add(current)
            
            # 探索邻居
            for neighbor in self.get_neighbors(current):
                if neighbor in closed_set:
                    continue
                
                # 计算新的g_cost
                new_g = current.g_cost + neighbor.h_cost  # 使用h_cost作为移动代价
                
                if neighbor not in open_dict or new_g < neighbor.g_cost:
                    neighbor.g_cost = new_g
                    neighbor.h_cost = self.heuristic(neighbor, goal_node)
                    neighbor.f_cost = neighbor.g_cost + neighbor.h_cost
                    neighbor.parent = current
                    
                    if neighbor not in open_dict:
                        heapq.heappush(open_list, neighbor)
                        open_dict[neighbor] = neighbor
        
        # 未找到路径
        print("Warning: No path found!")
        return [start_world, goal_world]
    
    def _reconstruct_path(self, node: Node) -> List[np.ndarray]:
        """重建路径"""
        path = []
        current = node
        
        while current is not None:
            world_pos = self.grid_to_world((current.y, current.x))
            path.append(world_pos)
            current = current.parent
        
        # 反转路径 (从起点到终点)
        path.reverse()
        
        # 平滑路径
        path = self._smooth_path(path)
        
        return path
    
    def _smooth_path(self, path: List[np.ndarray], factor: int = 2) -> List[np.ndarray]:
        """路径平滑 (简单的线性插值)"""
        if len(path) < 2:
            return path
        
        smoothed = []
        for i in range(len(path) - 1):
            p1 = path[i]
            p2 = path[i + 1]
            
            for t in range(factor):
                alpha = t / factor
                point = p1 * (1 - alpha) + p2 * alpha
                smoothed.append(point)
        
        smoothed.append(path[-1])
        return smoothed
    
    def get_path_length(self, path: List[np.ndarray]) -> float:
        """计算路径长度"""
        length = 0
        for i in range(len(path) - 1):
            length += np.linalg.norm(path[i+1] - path[i])
        return length
    
    def visualize_grid(self, path: List[np.ndarray] = None) -> str:
        """可视化网格 (文本输出)"""
        visual = self.grid.copy()
        
        # 标记路径
        if path:
            for point in path:
                grid_pos = self.world_to_grid(point)
                if 0 <= grid_pos[0] < self.grid_size[0] and 0 <= grid_pos[1] < self.grid_size[1]:
                    visual[grid_pos[0], grid_pos[1]] = 4  # 4表示路径
        
        # 转换为字符
        chars = {
            0: '.',   # 空闲
            1: '█',   # 障碍物
            2: 'S',   # 起点
            3: 'G',   # 终点
            4: '*'    # 路径
        }
        
        lines = []
        for row in visual:
            lines.append(''.join(chars.get(cell, '?') for cell in row))
        
        return '\n'.join(lines)


class DynamicWindowApproach:
    """动态窗口法 (DWA) 局部避障"""
    
    def __init__(self, v_max: float = 0.5, w_max: float = 1.0,
                 acc_max: float = 2.0, dt: float = 0.1):
        """
        初始化DWA
        
        Args:
            v_max: 最大线速度 (m/s)
            w_max: 最大角速度 (rad/s)
            acc_max: 最大加速度 (m/s^2)
            dt: 时间步长 (s)
        """
        self.v_max = v_max
        self.w_max = w_max
        self.acc_max = acc_max
        self.dt = dt
        
        # 机器人参数
        self.robot_radius = 0.3
        
        # 安全参数
        self.safety_margin = 0.2
    
    def compute_dynamic_window(self, v_current: float, w_current: float) -> Tuple[float, float, float, float]:
        """
        计算动态窗口
        
        Returns:
            (v_min, v_max, w_min, w_max)
        """
        # 速度窗口
        vs = [0, self.v_max, -self.w_max, self.w_max]
        
        # 动态窗口 (考虑加速度限制)
        vd = [
            max(0, v_current - self.acc_max * self.dt),
            min(self.v_max, v_current + self.acc_max * self.dt),
            max(-self.w_max, w_current - self.acc_max * self.dt),
            min(self.w_max, w_current + self.acc_max * self.dt)
        ]
        
        # 取交集
        return [
            max(vs[0], vd[0]),
            min(vs[1], vd[1]),
            max(vs[2], vd[2]),
            min(vs[3], vd[3])
        ]
    
    def predict_trajectory(self, v: float, w: float, 
                          pos: np.ndarray, heading: float) -> List[np.ndarray]:
        """预测轨迹"""
        trajectory = []
        x, y = pos[0], pos[1]
        
        for _ in range(10):  # 预测10步
            x += v * np.cos(heading) * self.dt
            y += v * np.sin(heading) * self.dt
            heading += w * self.dt
            trajectory.append(np.array([x, y, 0.0]))
        
        return trajectory
    
    def check_collision(self, trajectory: List[np.ndarray], 
                       obstacles: List[np.ndarray]) -> bool:
        """检查碰撞"""
        for point in trajectory:
            for obs in obstacles:
                dist = np.linalg.norm(point[:2] - obs[:2])
                if dist < self.robot_radius + self.safety_margin:
                    return True
        return False
    
    def objective_function(self, v: float, w: float,
                          trajectory: List[np.ndarray],
                          goal: np.ndarray) -> float:
        """目标函数"""
        # 距离目标的代价
        final_pos = trajectory[-1]
        goal_dist = np.linalg.norm(final_pos[:2] - goal[:2])
        
        # 速度代价 (倾向于高速)
        velocity_score = v / self.v_max
        
        # 距离代价 (倾向于接近目标)
        distance_score = 1.0 / (1.0 + goal_dist)
        
        # 综合得分
        return 0.5 * velocity_score + 0.5 * distance_score
    
    def compute_control(self, pos: np.ndarray, heading: float,
                       v_current: float, w_current: float,
                       goal: np.ndarray, 
                       obstacles: List[np.ndarray]) -> Tuple[float, float]:
        """
        计算最优控制
        
        Returns:
            (v, w) 最优线速度和角速度
        """
        # 计算动态窗口
        v_min, v_max, w_min, w_max = self.compute_dynamic_window(v_current, w_current)
        
        best_score = -float('inf')
        best_v, best_w = 0.0, 0.0
        
        # 采样动态窗口
        v_samples = np.linspace(v_min, v_max, 10)
        w_samples = np.linspace(w_min, w_max, 10)
        
        for v in v_samples:
            for w in w_samples:
                # 预测轨迹
                trajectory = self.predict_trajectory(v, w, pos, heading)
                
                # 检查碰撞
                if self.check_collision(trajectory, obstacles):
                    continue
                
                # 计算得分
                score = self.objective_function(v, w, trajectory, goal)
                
                if score > best_score:
                    best_score = score
                    best_v, best_w = v, w
        
        return best_v, best_w


class HybridAStar:
    """混合A* (连续空间 + 离散搜索)"""
    
    def __init__(self, resolution: float = 0.1):
        """
        初始化混合A*
        
        Args:
            resolution: 网格分辨率 (米)
        """
        self.resolution = resolution
        self.heading_bins = 72  # 5度分辨率
        
        # 移动原语 (前进、左转、右转)
        self.motions = [
            (0.3, 0),    # 直行
            (0.2, 0.5),  # 左转
            (0.2, -0.5), # 右转
            (0.15, 1.0), # 急左转
            (0.15, -1.0) # 急右转
        ]
    
    def discretize_heading(self, heading: float) -> int:
        """离散化朝向"""
        return int((heading + np.pi) / (2 * np.pi) * self.heading_bins) % self.heading_bins
    
    def find_path(self, start: np.ndarray, start_heading: float,
                 goal: np.ndarray, obstacles: List[np.ndarray]) -> List[Tuple[np.ndarray, float]]:
        """
        混合A*路径规划
        
        Returns:
            [(位置, 朝向), ...] 路径点列表
        """
        # 简化版：返回直线路径
        path = []
        steps = int(np.linalg.norm(goal - start) / self.resolution)
        
        for i in range(steps + 1):
            t = i / max(steps, 1)
            pos = start * (1 - t) + goal * t
            heading = np.arctan2(goal[1] - start[1], goal[0] - start[0])
            path.append((pos, heading))
        
        return path


def test_astar():
    """测试A*算法"""
    print("=" * 60)
    print("Testing A* Path Planning")
    print("=" * 60)
    
    # 创建规划器
    planner = AStarPlanner(grid_size=(30, 30), cell_size=0.2)
    
    # 添加障碍物
    planner.add_circle_obstacle(np.array([1.0, 0.0, 0.0]), radius=0.3)
    planner.add_circle_obstacle(np.array([2.0, 0.5, 0.0]), radius=0.2)
    planner.add_rect_obstacle(np.array([3.0, -0.3, 0.0]), size=(0.4, 0.2))
    
    # 起点和终点
    start = np.array([0.0, 0.0, 0.0])
    goal = np.array([4.0, 0.0, 0.0])
    
    # 规划路径
    path = planner.find_path(start, goal)
    
    print(f"Start: {start}")
    print(f"Goal: {goal}")
    print(f"Path length: {planner.get_path_length(path):.2f} m")
    print(f"Path points: {len(path)}")
    
    # 可视化
    print("\nGrid visualization:")
    print(planner.visualize_grid(path))
    
    return path


def test_dwa():
    """测试DWA算法"""
    print("\n" + "=" * 60)
    print("Testing Dynamic Window Approach")
    print("=" * 60)
    
    dwa = DynamicWindowApproach()
    
    # 初始状态
    pos = np.array([0.0, 0.0, 0.0])
    heading = 0.0
    v_current = 0.0
    w_current = 0.0
    
    # 目标
    goal = np.array([3.0, 0.0, 0.0])
    
    # 障碍物
    obstacles = [
        np.array([1.5, 0.2, 0.0]),
        np.array([2.0, -0.3, 0.0])
    ]
    
    print(f"Start: {pos}")
    print(f"Goal: {goal}")
    print(f"Obstacles: {len(obstacles)}")
    
    # 模拟几步
    for step in range(10):
        v, w = dwa.compute_control(pos, heading, v_current, w_current, goal, obstacles)
        
        # 更新状态
        pos[0] += v * np.cos(heading) * dwa.dt
        pos[1] += v * np.sin(heading) * dwa.dt
        heading += w * dwa.dt
        v_current = v
        w_current = w
        
        print(f"Step {step}: pos={pos[:2]}, v={v:.2f}, w={w:.2f}")
    
    return True


if __name__ == "__main__":
    test_astar()
    test_dwa()
    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)

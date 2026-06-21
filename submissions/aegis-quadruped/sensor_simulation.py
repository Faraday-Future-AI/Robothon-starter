#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LiDAR传感器模拟
用于四足机器人环境感知
"""
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
import math


@dataclass
class LiDARPoint:
    """LiDAR点"""
    angle: float      # 角度 (弧度)
    distance: float   # 距离 (米)
    x: float          # 世界坐标x
    y: float          # 世界坐标y
    intensity: float  # 强度 (0-1)


class LiDARSensor:
    """LiDAR传感器模拟器"""
    
    def __init__(self, 
                 num_rays: int = 360,
                 max_range: float = 10.0,
                 min_range: float = 0.1,
                 noise_std: float = 0.02,
                 fov: float = 2 * np.pi):
        """
        初始化LiDAR
        
        Args:
            num_rays: 射线数量
            max_range: 最大测量距离 (米)
            min_range: 最小测量距离 (米)
            noise_std: 噪声标准差 (米)
            fov: 视场角 (弧度), 默认360度
        """
        self.num_rays = num_rays
        self.max_range = max_range
        self.min_range = min_range
        self.noise_std = noise_std
        self.fov = fov
        
        # 射线角度
        self.ray_angles = np.linspace(-fov/2, fov/2, num_rays)
        
        # 点云数据
        self.point_cloud: List[LiDARPoint] = []
    
    def ray_cast(self, origin: np.ndarray, angle: float, 
                obstacles: List[Tuple[np.ndarray, float]]) -> float:
        """
        射线投射
        
        Args:
            origin: 射线起点 [x, y, z]
            angle: 射线角度 (相对于机器人朝向)
            obstacles: 障碍物列表 [(center, radius), ...]
        
        Returns:
            测量距离 (米)
        """
        # 射线方向
        direction = np.array([np.cos(angle), np.sin(angle), 0])
        
        min_dist = self.max_range
        
        for obs_center, obs_radius in obstacles:
            # 计算射线与圆的交点
            oc = origin[:2] - obs_center[:2]
            
            # 二次方程参数
            a = 1.0  # direction已经是单位向量
            b = 2 * np.dot(oc, direction[:2])
            c = np.dot(oc, oc) - obs_radius**2
            
            discriminant = b**2 - 4*a*c
            
            if discriminant >= 0:
                sqrt_disc = np.sqrt(discriminant)
                t1 = (-b - sqrt_disc) / (2*a)
                t2 = (-b + sqrt_disc) / (2*a)
                
                # 取最近的有效交点
                if t1 > 0 and t1 < min_dist:
                    min_dist = t1
                elif t2 > 0 and t2 < min_dist:
                    min_dist = t2
        
        return min_dist
    
    def scan(self, robot_pos: np.ndarray, robot_heading: float,
            obstacles: List[Tuple[np.ndarray, float]],
            walls: List[Tuple[np.ndarray, np.ndarray]] = None) -> List[LiDARPoint]:
        """
        执行扫描
        
        Args:
            robot_pos: 机器人位置 [x, y, z]
            robot_heading: 机器人朝向 (弧度)
            obstacles: 圆形障碍物 [(center, radius), ...]
            walls: 墙壁 [(start, end), ...]
        
        Returns:
            LiDAR点列表
        """
        self.point_cloud = []
        
        for i, ray_angle in enumerate(self.ray_angles):
            # 世界坐标角度
            world_angle = robot_heading + ray_angle
            
            # 射线投射
            dist = self.ray_cast(robot_pos, world_angle, obstacles)
            
            # 添加墙壁检测
            if walls:
                wall_dist = self._ray_wall_intersect(robot_pos, world_angle, walls)
                dist = min(dist, wall_dist)
            
            # 添加噪声
            if dist < self.max_range:
                dist += np.random.normal(0, self.noise_std)
                dist = max(self.min_range, dist)
            
            # 计算交点坐标
            x = robot_pos[0] + dist * np.cos(world_angle)
            y = robot_pos[1] + dist * np.sin(world_angle)
            
            # 强度 (简单模型: 距离越远强度越弱)
            intensity = max(0, 1.0 - dist / self.max_range)
            
            point = LiDARPoint(
                angle=ray_angle,
                distance=dist,
                x=x,
                y=y,
                intensity=intensity
            )
            
            self.point_cloud.append(point)
        
        return self.point_cloud
    
    def _ray_wall_intersect(self, origin: np.ndarray, angle: float,
                           walls: List[Tuple[np.ndarray, np.ndarray]]) -> float:
        """射线与墙壁交点检测"""
        direction = np.array([np.cos(angle), np.sin(angle)])
        
        min_dist = self.max_range
        
        for wall_start, wall_end in walls:
            wall_vec = wall_end[:2] - wall_start[:2]
            wall_normal = np.array([-wall_vec[1], wall_vec[0]])
            wall_normal = wall_normal / np.linalg.norm(wall_normal)
            
            denom = np.dot(direction[:2], wall_normal)
            if abs(denom) < 1e-6:
                continue
            
            t = np.dot(wall_start[:2] - origin[:2], wall_normal) / denom
            
            if t > 0 and t < min_dist:
                # 检查交点是否在线段上
                hit_point = origin[:2] + t * direction[:2]
                t_wall = np.dot(hit_point - wall_start[:2], wall_vec) / np.dot(wall_vec, wall_vec)
                
                if 0 <= t_wall <= 1:
                    min_dist = t
        
        return min_dist
    
    def get_obstacle_map(self, grid_size: Tuple[int, int] = (50, 50),
                        cell_size: float = 0.2) -> np.ndarray:
        """
        生成障碍物地图
        
        Args:
            grid_size: 网格大小 (rows, cols)
            cell_size: 单元格大小 (米)
        
        Returns:
            占据栅格地图 (0=空闲, 1=占据)
        """
        grid = np.zeros(grid_size, dtype=int)
        
        for point in self.point_cloud:
            if point.distance < self.max_range:
                # 转换为网格坐标
                grid_x = int(point.x / cell_size + grid_size[1] // 2)
                grid_y = int(point.y / cell_size + grid_size[0] // 2)
                
                if 0 <= grid_x < grid_size[1] and 0 <= grid_y < grid_size[0]:
                    grid[grid_y, grid_x] = 1
        
        return grid
    
    def get_closest_obstacle(self) -> Optional[LiDARPoint]:
        """获取最近的障碍物"""
        if not self.point_cloud:
            return None
        
        return min(self.point_cloud, key=lambda p: p.distance)
    
    def get_obstacle_direction(self) -> float:
        """获取最近障碍物的方向 (相对于机器人)"""
        closest = self.get_closest_obstacle()
        if closest:
            return closest.angle
        return 0.0
    
    def get_free_direction(self) -> float:
        """获取最空旷的方向"""
        if not self.point_cloud:
            return 0.0
        
        # 找到距离最大的方向
        max_dist_point = max(self.point_cloud, key=lambda p: p.distance)
        return max_dist_point.angle
    
    def detect_walls(self, threshold: float = 0.5) -> List[Tuple[float, float]]:
        """
        检测墙壁 (连续的高距离区域)
        
        Returns:
            [(start_angle, end_angle), ...] 墙壁角度范围
        """
        if not self.point_cloud:
            return []
        
        walls = []
        in_wall = False
        wall_start = 0
        
        for i, point in enumerate(self.point_cloud):
            if point.distance > self.max_range * 0.8:  # 远距离
                if not in_wall:
                    wall_start = point.angle
                    in_wall = True
            else:
                if in_wall:
                    walls.append((wall_start, self.point_cloud[i-1].angle))
                    in_wall = False
        
        if in_wall:
            walls.append((wall_start, self.point_cloud[-1].angle))
        
        return walls
    
    def to_polar(self) -> Tuple[np.ndarray, np.ndarray]:
        """转换为极坐标格式"""
        angles = np.array([p.angle for p in self.point_cloud])
        distances = np.array([p.distance for p in self.point_cloud])
        return angles, distances
    
    def to_cartesian(self) -> np.ndarray:
        """转换为笛卡尔坐标 (相对于机器人)"""
        points = []
        for p in self.point_cloud:
            x = p.distance * np.cos(p.angle)
            y = p.distance * np.sin(p.angle)
            points.append([x, y])
        return np.array(points)


class DepthCamera:
    """深度相机模拟器"""
    
    def __init__(self, width: int = 640, height: int = 480,
                 fov_h: float = 60, fov_v: float = 45,
                 max_depth: float = 10.0):
        """
        初始化深度相机
        
        Args:
            width: 图像宽度 (像素)
            height: 图像高度 (像素)
            fov_h: 水平视场角 (度)
            fov_v: 垂直视场角 (度)
            max_depth: 最大深度 (米)
        """
        self.width = width
        self.height = height
        self.fov_h = np.radians(fov_h)
        self.fov_v = np.radians(fov_v)
        self.max_depth = max_depth
        
        # 内参矩阵
        self.fx = width / (2 * np.tan(self.fov_h / 2))
        self.fy = height / (2 * np.tan(self.fov_v / 2))
        self.cx = width / 2
        self.cy = height / 2
    
    def project_point(self, point_3d: np.ndarray, 
                     camera_pos: np.ndarray,
                     camera_rot: np.ndarray) -> Optional[Tuple[int, int, float]]:
        """
        将3D点投影到图像平面
        
        Returns:
            (u, v, depth) 或 None (超出视场)
        """
        # 相机坐标系
        point_cam = camera_rot.T @ (point_3d - camera_pos)
        
        if point_cam[2] <= 0:
            return None
        
        # 投影
        u = int(self.fx * point_cam[0] / point_cam[2] + self.cx)
        v = int(self.fy * point_cam[1] / point_cam[2] + self.cy)
        
        if 0 <= u < self.width and 0 <= v < self.height:
            return (u, v, point_cam[2])
        
        return None
    
    def render_depth_map(self, robot_pos: np.ndarray, robot_heading: float,
                        obstacles: List[Tuple[np.ndarray, float]]) -> np.ndarray:
        """
        渲染深度图
        
        Returns:
            深度图 (height, width), 值为深度 (米)
        """
        depth_map = np.ones((self.height, self.width)) * self.max_depth
        
        # 相机旋转矩阵
        rot = np.array([
            [np.cos(robot_heading), -np.sin(robot_heading), 0],
            [np.sin(robot_heading), np.cos(robot_heading), 0],
            [0, 0, 1]
        ])
        
        for y in range(self.height):
            for x in range(self.width):
                # 反投影到相机坐标系
                x_cam = (x - self.cx) / self.fx
                y_cam = (y - self.cy) / self.fy
                z_cam = 1.0
                
                point_cam = np.array([x_cam, y_cam, z_cam])
                point_world = rot @ point_cam + robot_pos
                
                # 射线投射
                direction = point_world - robot_pos
                direction = direction / np.linalg.norm(direction)
                
                min_dist = self.max_depth
                for obs_center, obs_radius in obstacles:
                    oc = robot_pos[:2] - obs_center[:2]
                    a = 1.0
                    b = 2 * np.dot(oc, direction[:2])
                    c = np.dot(oc, oc) - obs_radius**2
                    
                    discriminant = b**2 - 4*a*c
                    if discriminant >= 0:
                        sqrt_disc = np.sqrt(discriminant)
                        t1 = (-b - sqrt_disc) / (2*a)
                        if t1 > 0 and t1 < min_dist:
                            min_dist = t1
                
                depth_map[y, x] = min_dist
        
        return depth_map


class IMUSensor:
    """IMU传感器模拟器"""
    
    def __init__(self, noise_std: float = 0.01):
        """
        初始化IMU
        
        Args:
            noise_std: 噪声标准差
        """
        self.noise_std = noise_std
        
        # 状态
        self.acceleration = np.zeros(3)
        self.angular_velocity = np.zeros(3)
        self.orientation = np.zeros(3)  # roll, pitch, yaw
    
    def update(self, linear_acc: np.ndarray, angular_vel: np.ndarray,
              dt: float = 0.002):
        """更新IMU数据"""
        # 添加噪声
        self.acceleration = linear_acc + np.random.normal(0, self.noise_std, 3)
        self.angular_velocity = angular_vel + np.random.normal(0, self.noise_std, 3)
        
        # 积分得到姿态
        self.orientation += self.angular_velocity * dt
    
    def get_gravity_compensated_acceleration(self) -> np.ndarray:
        """获取重力补偿后的加速度"""
        # 重力向量 (世界坐标系)
        gravity_world = np.array([0, 0, -9.81])
        
        # 转换到机体坐标系
        R = self._euler_to_rotation(self.orientation)
        gravity_body = R.T @ gravity_world
        
        return self.acceleration - gravity_body
    
    def _euler_to_rotation(self, euler: np.ndarray) -> np.ndarray:
        """欧拉角转旋转矩阵"""
        roll, pitch, yaw = euler
        
        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(roll), -np.sin(roll)],
            [0, np.sin(roll), np.cos(roll)]
        ])
        
        Ry = np.array([
            [np.cos(pitch), 0, np.sin(pitch)],
            [0, 1, 0],
            [-np.sin(pitch), 0, np.cos(pitch)]
        ])
        
        Rz = np.array([
            [np.cos(yaw), -np.sin(yaw), 0],
            [np.sin(yaw), np.cos(yaw), 0],
            [0, 0, 1]
        ])
        
        return Rz @ Ry @ Rx


class SensorFusion:
    """传感器融合"""
    
    def __init__(self):
        self.lidar = LiDARSensor()
        self.imu = IMUSensor()
        self.depth_camera = DepthCamera()
    
    def fuse_localization(self, robot_pos: np.ndarray, robot_heading: float,
                         lidar_data: List[LiDARPoint],
                         known_map: np.ndarray = None) -> np.ndarray:
        """
        融合定位
        
        使用LiDAR数据和IMU数据进行定位
        """
        # 简化版：返回原始位置
        # 实际应用中可以使用粒子滤波或EKF
        return robot_pos
    
    def detect_features(self, lidar_data: List[LiDARPoint]) -> dict:
        """检测环境特征"""
        features = {
            'closest_obstacle': self.lidar.get_closest_obstacle(),
            'free_direction': self.lidar.get_free_direction(),
            'walls': self.lidar.detect_walls(),
            'obstacle_map': self.lidar.get_obstacle_map()
        }
        return features


def test_lidar():
    """测试LiDAR"""
    print("=" * 60)
    print("Testing LiDAR Sensor")
    print("=" * 60)
    
    lidar = LiDARSensor(num_rays=360, max_range=5.0)
    
    # 机器人位置
    robot_pos = np.array([0.0, 0.0, 0.3])
    robot_heading = 0.0
    
    # 障碍物
    obstacles = [
        (np.array([2.0, 0.0, 0.0]), 0.3),  # 前方
        (np.array([1.0, 1.0, 0.0]), 0.2),  # 右前方
        (np.array([1.0, -1.0, 0.0]), 0.2), # 左前方
    ]
    
    # 扫描
    point_cloud = lidar.scan(robot_pos, robot_heading, obstacles)
    
    print(f"Robot position: {robot_pos}")
    print(f"Number of rays: {len(point_cloud)}")
    
    # 最近障碍物
    closest = lidar.get_closest_obstacle()
    print(f"Closest obstacle: {closest.distance:.2f}m at {np.degrees(closest.angle):.1f}°")
    
    # 最空旷方向
    free_dir = lidar.get_free_direction()
    print(f"Free direction: {np.degrees(free_dir):.1f}°")
    
    # 极坐标格式
    angles, distances = lidar.to_polar()
    print(f"Distance range: {distances.min():.2f}m - {distances.max():.2f}m")
    
    return True


def test_imu():
    """测试IMU"""
    print("\n" + "=" * 60)
    print("Testing IMU Sensor")
    print("=" * 60)
    
    imu = IMUSensor()
    
    # 模拟运动
    for i in range(100):
        linear_acc = np.array([0.1, 0, 0])  # 前进加速度
        angular_vel = np.array([0, 0, 0.1])  # 偏航角速度
        imu.update(linear_acc, angular_vel)
    
    print(f"Orientation: {np.degrees(imu.orientation)}")
    print(f"Angular velocity: {np.degrees(imu.angular_velocity)}")
    
    # 重力补偿
    compensated = imu.get_gravity_compensated_acceleration()
    print(f"Gravity compensated acc: {compensated}")
    
    return True


if __name__ == "__main__":
    test_lidar()
    test_imu()
    print("\n" + "=" * 60)
    print("All sensor tests completed!")
    print("=" * 60)

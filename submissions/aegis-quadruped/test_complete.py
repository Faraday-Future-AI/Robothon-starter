#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整测试套件
覆盖所有模块
"""
import sys
import unittest
import numpy as np
from pathlib import Path

# 添加当前目录
sys.path.insert(0, str(Path(__file__).parent))


class TestPathPlanning(unittest.TestCase):
    """测试路径规划"""
    
    def test_astar_initialization(self):
        """测试A*初始化"""
        from path_planning import AStarPlanner
        planner = AStarPlanner(grid_size=(30, 30), cell_size=0.2)
        self.assertEqual(planner.grid_size, (30, 30))
        self.assertEqual(planner.cell_size, 0.2)
    
    def test_world_grid_conversion(self):
        """测试坐标转换"""
        from path_planning import AStarPlanner
        planner = AStarPlanner(grid_size=(30, 30), cell_size=0.2)
        
        # 测试世界坐标到网格坐标
        world_pos = np.array([1.0, 0.5, 0.0])
        grid_pos = planner.world_to_grid(world_pos)
        
        self.assertIsInstance(grid_pos, tuple)
        self.assertEqual(len(grid_pos), 2)
    
    def test_obstacle_addition(self):
        """测试障碍物添加"""
        from path_planning import AStarPlanner
        planner = AStarPlanner(grid_size=(30, 30), cell_size=0.2)
        
        # 添加圆形障碍物
        center = np.array([1.0, 0.0, 0.0])
        planner.add_circle_obstacle(center, radius=0.3)
        
        # 检查网格
        grid_pos = planner.world_to_grid(center)
        self.assertEqual(planner.grid[grid_pos[0], grid_pos[1]], 1)
    
    def test_path_finding(self):
        """测试路径规划"""
        from path_planning import AStarPlanner
        planner = AStarPlanner(grid_size=(30, 30), cell_size=0.2)
        
        # 添加障碍物
        planner.add_circle_obstacle(np.array([1.0, 0.0, 0.0]), radius=0.3)
        
        # 规划路径
        start = np.array([0.0, 0.0, 0.0])
        goal = np.array([3.0, 0.0, 0.0])
        path = planner.find_path(start, goal)
        
        self.assertGreater(len(path), 0)
        self.assertTrue(np.allclose(path[0][:2], start[:2], atol=0.1))
        self.assertTrue(np.allclose(path[-1][:2], goal[:2], atol=0.5))


class TestDWA(unittest.TestCase):
    """测试DWA"""
    
    def test_dwa_initialization(self):
        """测试DWA初始化"""
        from path_planning import DynamicWindowApproach
        dwa = DynamicWindowApproach(v_max=0.5, w_max=1.0)
        
        self.assertEqual(dwa.v_max, 0.5)
        self.assertEqual(dwa.w_max, 1.0)
    
    def test_dynamic_window(self):
        """测试动态窗口计算"""
        from path_planning import DynamicWindowApproach
        dwa = DynamicWindowApproach()
        
        v_min, v_max, w_min, w_max = dwa.compute_dynamic_window(0.3, 0.2)
        
        self.assertLessEqual(v_min, v_max)
        self.assertLessEqual(w_min, w_max)
    
    def test_trajectory_prediction(self):
        """测试轨迹预测"""
        from path_planning import DynamicWindowApproach
        dwa = DynamicWindowApproach()
        
        trajectory = dwa.predict_trajectory(0.5, 0.1, np.zeros(3), 0.0)
        
        self.assertEqual(len(trajectory), 10)
        self.assertGreater(trajectory[-1][0], 0)  # 应该向前移动


class TestLiDAR(unittest.TestCase):
    """测试LiDAR"""
    
    def test_lidar_initialization(self):
        """测试LiDAR初始化"""
        from sensor_simulation import LiDARSensor
        lidar = LiDARSensor(num_rays=180, max_range=5.0)
        
        self.assertEqual(lidar.num_rays, 180)
        self.assertEqual(lidar.max_range, 5.0)
    
    def test_ray_casting(self):
        """测试射线投射"""
        from sensor_simulation import LiDARSensor
        lidar = LiDARSensor(num_rays=36)
        
        origin = np.array([0.0, 0.0, 0.0])
        obstacles = [(np.array([2.0, 0.0, 0.0]), 0.3)]
        
        dist = lidar.ray_cast(origin, 0.0, obstacles)
        
        self.assertGreater(dist, 0)
        self.assertLess(dist, 5.0)
    
    def test_scan(self):
        """测试扫描"""
        from sensor_simulation import LiDARSensor
        lidar = LiDARSensor(num_rays=36)
        
        robot_pos = np.array([0.0, 0.0, 0.3])
        obstacles = [(np.array([2.0, 0.0, 0.0]), 0.3)]
        
        point_cloud = lidar.scan(robot_pos, 0.0, obstacles)
        
        self.assertEqual(len(point_cloud), 36)
        self.assertGreater(point_cloud[0].distance, 0)


class TestIMU(unittest.TestCase):
    """测试IMU"""
    
    def test_imu_initialization(self):
        """测试IMU初始化"""
        from sensor_simulation import IMUSensor
        imu = IMUSensor()
        
        self.assertEqual(imu.noise_std, 0.01)
    
    def test_imu_update(self):
        """测试IMU更新"""
        from sensor_simulation import IMUSensor
        imu = IMUSensor()
        
        linear_acc = np.array([0.1, 0, 0])
        angular_vel = np.array([0, 0, 0.1])
        
        imu.update(linear_acc, angular_vel, dt=0.1)
        
        self.assertNotEqual(imu.orientation[2], 0)


class TestAdvancedAvoidance(unittest.TestCase):
    """测试高级避障"""
    
    def test_avoidance_initialization(self):
        """测试避障初始化"""
        from advanced_avoidance import AdvancedObstacleAvoidance
        avoidance = AdvancedObstacleAvoidance()
        
        self.assertIsNotNone(avoidance.global_planner)
        self.assertIsNotNone(avoidance.local_planner)
    
    def test_navigation_initialization(self):
        """测试导航初始化"""
        from advanced_avoidance import AdvancedObstacleAvoidance
        avoidance = AdvancedObstacleAvoidance()
        
        start = np.array([0.0, 0.0, 0.0])
        goal = np.array([5.0, 0.0, 0.0])
        obstacles = [(np.array([2.0, 0.0, 0.0]), 0.3)]
        
        avoidance.initialize(start, goal, obstacles)
        
        self.assertIsNotNone(avoidance.state)
        self.assertGreater(len(avoidance.state.path), 0)  # 路径应该有多个点


class TestEnhancedController(unittest.TestCase):
    """测试增强控制器"""
    
    def test_controller_import(self):
        """测试控制器导入"""
        from aegis_zmp_v2 import AegisEnhancedController
        self.assertTrue(True)
    
    def test_hud_data(self):
        """测试HUD数据"""
        from aegis_zmp_v2 import HUDData
        
        hud = HUDData(
            timestamp=0.0,
            body_pos=np.array([0.0, 0.0, 0.3]),
            body_vel=np.zeros(6),
            foot_forces=[0.0, 0.0, 0.0, 0.0],
            joint_angles={},
            energy_consumption=0.0,
            zmp_position=np.zeros(2),
            task_name="Test"
        )
        
        self.assertEqual(hud.task_name, "Test")


class TestIntegration(unittest.TestCase):
    """集成测试"""
    
    def test_full_pipeline(self):
        """测试完整流程"""
        # 导入所有模块
        from path_planning import AStarPlanner, DynamicWindowApproach
        from sensor_simulation import LiDARSensor, IMUSensor
        from advanced_avoidance import AdvancedObstacleAvoidance
        
        # 创建组件
        planner = AStarPlanner()
        dwa = DynamicWindowApproach()
        lidar = LiDARSensor()
        imu = IMUSensor()
        avoidance = AdvancedObstacleAvoidance()
        
        # 验证所有组件可用
        self.assertIsNotNone(planner)
        self.assertIsNotNone(dwa)
        self.assertIsNotNone(lidar)
        self.assertIsNotNone(imu)
        self.assertIsNotNone(avoidance)


def run_all_tests():
    """运行所有测试"""
    print("=" * 60)
    print("Running Complete Test Suite")
    print("=" * 60)
    
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    print("\n" + "=" * 60)
    if result.wasSuccessful():
        print("✅ All tests PASSED!")
    else:
        print(f"❌ Tests FAILED: {len(result.failures)} failures, {len(result.errors)} errors")
    print("=" * 60)
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)

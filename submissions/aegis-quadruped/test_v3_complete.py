#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aegis V3 - 完整测试套件
覆盖所有模块：A*、DWA、LiDAR、IMU、ZMP、步态、导航
"""
import sys
import unittest
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


class TestV3Controller(unittest.TestCase):
    """测试V3控制器"""
    
    def test_v3_controller_creation(self):
        """测试V3控制器创建"""
        import mujoco
        from aegis_zmp_v3 import create_v3_controller
        
        model_xml = """
        <mujoco>
            <worldbody>
                <body name="base" pos="0 0 0.3">
                    <freejoint name="root"/>
                    <geom size="0.1"/>
                    <body name="FL_foot" pos="0.2 0.2 0.0"><geom size="0.05"/></body>
                    <body name="FR_foot" pos="0.2 -0.2 0.0"><geom size="0.05"/></body>
                    <body name="RR_foot" pos="-0.2 -0.2 0.0"><geom size="0.05"/></body>
                    <body name="RL_foot" pos="-0.2 0.2 0.0"><geom size="0.05"/></body>
                </body>
            </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(model_xml)
        data = mujoco.MjData(model)
        
        controller = create_v3_controller(model, data)
        
        self.assertIsNotNone(controller)
        self.assertIsNotNone(controller.zmp_controller)
        self.assertIsNotNone(controller.gait_generator)
        self.assertIsNotNone(controller.terrain_adaptor)
        self.assertIsNotNone(controller.obstacle_manager)
        self.assertIsNotNone(controller.navigation_system)
    
    def test_v3_navigation_init(self):
        """测试V3导航初始化"""
        import mujoco
        from aegis_zmp_v3 import create_v3_controller
        
        model_xml = """
        <mujoco>
            <worldbody>
                <body name="base" pos="0 0 0.3">
                    <freejoint name="root"/>
                    <geom size="0.1"/>
                    <body name="FL_foot" pos="0.2 0.2 0.0"><geom size="0.05"/></body>
                    <body name="FR_foot" pos="0.2 -0.2 0.0"><geom size="0.05"/></body>
                    <body name="RR_foot" pos="-0.2 -0.2 0.0"><geom size="0.05"/></body>
                    <body name="RL_foot" pos="-0.2 0.2 0.0"><geom size="0.05"/></body>
                </body>
            </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(model_xml)
        data = mujoco.MjData(model)
        
        controller = create_v3_controller(model, data)
        
        # 初始化导航
        target = np.array([5.0, 0.0, 0.0])
        result = controller.initialize_navigation(target)
        
        self.assertTrue(result)
        self.assertEqual(controller.navigation_system.mode, "navigation")


class TestPathPlanning(unittest.TestCase):
    """测试A*路径规划"""
    
    def test_astar_initialization(self):
        """测试A*初始化"""
        from path_planning import AStarPlanner
        planner = AStarPlanner(grid_size=(50, 50), cell_size=0.2)
        self.assertEqual(planner.grid_size, (50, 50))
    
    def test_astar_path_finding(self):
        """测试A*路径规划"""
        from path_planning import AStarPlanner
        
        planner = AStarPlanner(grid_size=(30, 30), cell_size=0.2)
        planner.add_circle_obstacle(np.array([1.0, 0.0, 0.0]), radius=0.3)
        
        start = np.array([0.0, 0.0, 0.0])
        goal = np.array([3.0, 0.0, 0.0])
        
        path = planner.find_path(start, goal)
        
        self.assertGreater(len(path), 0)
        self.assertGreater(planner.get_path_length(path), 0)


class TestDWA(unittest.TestCase):
    """测试DWA避障"""
    
    def test_dwa_control(self):
        """测试DWA控制"""
        from path_planning import DynamicWindowApproach
        
        dwa = DynamicWindowApproach()
        
        pos = np.array([0.0, 0.0, 0.0])
        heading = 0.0
        v_current = 0.0
        w_current = 0.0
        goal = np.array([3.0, 0.0, 0.0])
        obstacles = [np.array([1.5, 0.0, 0.0])]
        
        v, w = dwa.compute_control(pos, heading, v_current, w_current, goal, obstacles)
        
        self.assertIsInstance(v, float)
        self.assertIsInstance(w, float)


class TestLiDAR(unittest.TestCase):
    """测试LiDAR"""
    
    def test_lidar_scan(self):
        """测试LiDAR扫描"""
        from sensor_simulation import LiDARSensor
        
        lidar = LiDARSensor(num_rays=36, max_range=5.0)
        
        robot_pos = np.array([0.0, 0.0, 0.3])
        obstacles = [(np.array([2.0, 0.0, 0.0]), 0.3)]
        
        point_cloud = lidar.scan(robot_pos, 0.0, obstacles)
        
        self.assertEqual(len(point_cloud), 36)
        self.assertGreater(point_cloud[0].distance, 0)


class TestIMU(unittest.TestCase):
    """测试IMU"""
    
    def test_imu_update(self):
        """测试IMU更新"""
        from sensor_simulation import IMUSensor
        
        imu = IMUSensor()
        
        linear_acc = np.array([0.1, 0, 0])
        angular_vel = np.array([0, 0, 0.1])
        
        imu.update(linear_acc, angular_vel, dt=0.1)
        
        self.assertGreater(abs(imu.orientation[2]), 0)


class TestZMP(unittest.TestCase):
    """测试ZMP控制"""
    
    def test_zmp_computation(self):
        """测试ZMP计算"""
        import mujoco
        from aegis_zmp_v3 import EnhancedZMPController
        
        model_xml = """
        <mujoco>
            <worldbody>
                <body name="base" pos="0 0 0.3">
                    <freejoint name="root"/>
                    <geom size="0.1"/>
                </body>
            </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(model_xml)
        data = mujoco.MjData(model)
        
        controller = EnhancedZMPController(model, data, 0)
        
        foot_positions = [np.array([0.2, 0.2, 0.0]), np.array([0.2, -0.2, 0.0]),
                         np.array([-0.2, -0.2, 0.0]), np.array([-0.2, 0.2, 0.0])]
        foot_forces = [10.0, 10.0, 10.0, 10.0]
        
        zmp = controller.compute_zmp(foot_positions, foot_forces)
        
        self.assertEqual(zmp.shape, (2,))
        self.assertAlmostEqual(zmp[0], 0.0, places=5)


class TestGaitGenerator(unittest.TestCase):
    """测试步态生成器"""
    
    def test_gait_update(self):
        """测试步态更新"""
        from aegis_zmp_v3 import EnhancedGaitGenerator
        
        gait = EnhancedGaitGenerator(frequency=3.0)
        
        initial_phase = gait.phase
        gait.update(0.1)
        
        self.assertGreater(gait.phase, initial_phase)
    
    def test_leg_target(self):
        """测试腿部目标"""
        from aegis_zmp_v3 import EnhancedGaitGenerator
        
        gait = EnhancedGaitGenerator()
        
        for leg_idx in range(4):
            target = gait.get_leg_target(leg_idx)
            self.assertEqual(target.shape, (4,))


class TestIntegration(unittest.TestCase):
    """集成测试"""
    
    def test_full_system(self):
        """测试完整系统"""
        import mujoco
        from aegis_zmp_v3 import create_v3_controller
        from path_planning import AStarPlanner, DynamicWindowApproach
        from sensor_simulation import LiDARSensor, IMUSensor
        
        # 创建模型
        model_xml = """
        <mujoco>
            <worldbody>
                <body name="base" pos="0 0 0.3">
                    <freejoint name="root"/>
                    <geom size="0.1"/>
                    <body name="FL_foot" pos="0.2 0.2 0.0"><geom size="0.05"/></body>
                    <body name="FR_foot" pos="0.2 -0.2 0.0"><geom size="0.05"/></body>
                    <body name="RR_foot" pos="-0.2 -0.2 0.0"><geom size="0.05"/></body>
                    <body name="RL_foot" pos="-0.2 0.2 0.0"><geom size="0.05"/></body>
                </body>
            </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(model_xml)
        data = mujoco.MjData(model)
        
        # 创建所有组件
        controller = create_v3_controller(model, data)
        planner = AStarPlanner()
        dwa = DynamicWindowApproach()
        lidar = LiDARSensor()
        imu = IMUSensor()
        
        # 验证所有组件
        self.assertIsNotNone(controller)
        self.assertIsNotNone(planner)
        self.assertIsNotNone(dwa)
        self.assertIsNotNone(lidar)
        self.assertIsNotNone(imu)
        
        # 测试控制器功能
        controller.add_obstacle("test", np.array([1.0, 0.0, 0.0]))
        controller.set_gait_params(frequency=3.0)
        
        control = controller.compute_control()
        self.assertEqual(len(control), 8)


def run_all_tests():
    """运行所有测试"""
    print("=" * 60)
    print("Aegis V3 - Complete Test Suite")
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

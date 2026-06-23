"""
Aegis Franka Panda Smart Manipulation Controller
=============================================
模块化架构: 将系统拆分为独立模块，提高可维护性和可测试性

模块结构:
    - modules/types: 数据结构定义
    - modules/kinematics: 运动学求解 (FK, IK, Jacobian)
    - modules/trajectory: 轨迹规划 (最小抖动, 插值, 避障)
    - modules/control: 控制算法 (阻抗, 自适应, 视觉伺服)
    - modules/grasp: 抓取规划 (力估计, 滑移检测, 接触分类)
    - modules/task: 任务执行 (拾取, 放置, 堆叠, 分拣)
    - modules/utils: 工具函数 (碰撞检测, 工作空间分析)

作者: xiaoxiao0078
参赛ID: xiaoxiao0078
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Dict, List

import numpy as np

try:
    import mujoco
except ImportError:
    raise ImportError("请安装mujoco: pip install mujoco")

# 导入模块化组件
from modules import (
    JointState, CartesianPose, GraspPlan, TrajectoryPoint,
    KinematicsSolver, TrajectoryPlanner, ImpedanceController,
    ForceEstimator, SlipDetector, ContactClassifier, GraspPlanner,
    TaskExecutor, CollisionDetector, WorkspaceAnalyzer, TrajectoryRecorder
)


class FrankaController:
    """Franka Panda机械臂控制器 (模块化架构)"""
    
    # Franka Panda关节限位 (弧度)
    JOINT_LIMITS_LOW = np.array([-2.8973, -1.7628, -2.8973, -3.0718,
                                  -2.8973, -0.0175, -2.8973])
    JOINT_LIMITS_HIGH = np.array([2.8973, 1.7628, 2.8973, -0.0698,
                                   2.8973, 3.7525, 2.8973])
    
    # 默认初始位姿 (home position)
    HOME_QPOS = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
    
    def __init__(self, model_path: Optional[str] = None):
        """
        任务1: 加载MuJoCo模型并初始化仿真环境
        
        参数:
            model_path: MuJoCo XML模型路径，None则使用默认Franka模型
        """
        if model_path is None:
            project_root = Path(__file__).resolve().parent.parent.parent
            model_path = str(
                project_root / "vendor" / "mujoco_menagerie" / "franka_emika_panda" / "scene.xml"
            )
        
        self.model_path = model_path
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        
        # 初始化模块化组件
        self.kinematics = KinematicsSolver(self.model)
        self.trajectory_planner = TrajectoryPlanner(self.kinematics)
        self.impedance_controller = ImpedanceController(self.kinematics)
        self.force_estimator = ForceEstimator(self.model)
        self.slip_detector = SlipDetector()
        self.contact_classifier = ContactClassifier()
        self.grasp_planner = GraspPlanner(self.kinematics)
        self.task_executor = TaskExecutor(self)
        self.collision_detector = CollisionDetector(self.model)
        self.workspace_analyzer = WorkspaceAnalyzer(self.kinematics)
        self.trajectory_recorder = TrajectoryRecorder()
        
        # 重置到home位姿
        self.reset()
    
    def reset(self):
        """重置控制器状态"""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:7] = self.HOME_QPOS
        mujoco.mj_forward(self.model, self.data)
        
        # 重置模块状态
        self.force_estimator.reset()
        self.slip_detector.reset()
        self.contact_classifier.reset()
        self.trajectory_recorder.clear()
    
    # ==================== 任务2: 关节信息查询 ====================
    
    def get_joint_info(self) -> dict:
        """获取关节信息"""
        return {
            "num_joints": self.model.njnt,
            "num_dof": self.model.nv,
            "joint_names": [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
                           for i in range(min(7, self.model.njnt))],
            "joint_limits_low": self.JOINT_LIMITS_LOW.tolist(),
            "joint_limits_high": self.JOINT_LIMITS_HIGH.tolist()
        }
    
    # ==================== 任务3: 正运动学 ====================
    
    def forward_kinematics(self, qpos: np.ndarray) -> CartesianPose:
        """正运动学计算"""
        pos, orient = self.kinematics.forward_kinematics(self.data, qpos)
        return CartesianPose(position=pos, orientation=orient)
    
    # ==================== 任务4: 雅可比矩阵 ====================
    
    def get_jacobian(self, qpos: np.ndarray) -> tuple:
        """计算雅可比矩阵"""
        return self.kinematics.get_jacobian(self.data, qpos)
    
    # ==================== 任务5: 关节位置控制 ====================
    
    def set_joint_positions(self, target_qpos: np.ndarray, steps: int = 100) -> bool:
        """设置关节位置"""
        for _ in range(steps):
            error = target_qpos - self.data.qpos[:7]
            tau = 10 * error  # 简单P控制
            self.data.qpos[:7] += tau * 0.001
            mujoco.mj_forward(self.model, self.data)
        return True
    
    def _move_to_cartesian(self, target_pose: CartesianPose, steps: int = 100):
        """移动到笛卡尔位姿"""
        qpos = self.kinematics.inverse_kinematics(
            self.data, target_pose.position, target_pose.orientation
        )
        if qpos is not None:
            self.set_joint_positions(qpos, steps)
    
    def _move_to_cartesian_pos(self, target_pos: np.ndarray, steps: int = 100):
        """移动到笛卡尔位置"""
        qpos = self.kinematics.inverse_kinematics(self.data, target_pos)
        if qpos is not None:
            self.set_joint_positions(qpos, steps)
    
    # ==================== 任务6-8: 轨迹生成 ====================
    
    def linear_interpolation_joint(self, q_start: np.ndarray,
                                   q_end: np.ndarray, num_points: int = 50):
        """关节空间线性插值"""
        return self.trajectory_planner.linear_interpolation_joint(q_start, q_end, num_points)
    
    def linear_interpolation_cartesian(self, pose_start: CartesianPose,
                                       pose_end: CartesianPose, num_points: int = 50):
        """笛卡尔空间线性插值"""
        return self.trajectory_planner.linear_interpolation_cartesian(pose_start, pose_end, num_points)
    
    def _slerp(self, q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
        """SLERP姿态插值"""
        return self.trajectory_planner._slerp(q0, q1, t)
    
    def minimum_jerk_trajectory(self, q_start: np.ndarray,
                                q_end: np.ndarray, duration: float = 2.0):
        """最小抖动轨迹"""
        return self.trajectory_planner.minimum_jerk_trajectory(q_start, q_end, duration)
    
    # ==================== 任务9: 障碍物避让 ====================
    
    def obstacle_avoidance(self, q_current: np.ndarray,
                          obstacles: list, safety_margin: float = 0.1):
        """障碍物避让"""
        return self.trajectory_planner.obstacle_avoidance(q_current, obstacles, safety_margin)
    
    # ==================== 任务10: 工作空间分析 ====================
    
    def workspace_analysis(self, num_samples: int = 1000) -> dict:
        """工作空间分析"""
        return self.workspace_analyzer.analyze_workspace(self.data, num_samples)
    
    # ==================== 任务11-13: 抓取规划 ====================
    
    def compute_approach_vector(self, object_pos: np.ndarray,
                               camera_pos: Optional[np.ndarray] = None):
        """计算接近向量"""
        return self.grasp_planner.compute_approach_vector(object_pos, camera_pos)
    
    def compute_grasp_pose(self, object_pos: np.ndarray,
                          approach_vec: np.ndarray) -> GraspPlan:
        """计算抓取位姿"""
        return self.grasp_planner.compute_grasp_pose(object_pos, approach_vec)
    
    def pre_grasp_position(self, object_pos: np.ndarray, offset: float = 0.1):
        """预抓取位置"""
        return self.grasp_planner.pre_grasp_position(object_pos, offset)
    
    # ==================== 任务14: 夹爪控制 ====================
    
    def gripper_control(self, width: float, steps: int = 50) -> bool:
        """夹爪控制"""
        for _ in range(steps):
            self.data.ctrl[0] = width
            mujoco.mj_step(self.model, self.data)
        return True
    
    # ==================== 任务15: 力估计 ====================
    
    def force_estimation(self) -> dict:
        """力估计"""
        return self.force_estimator.estimate_force(self.data)
    
    # ==================== 任务16-17: 拾取和放置 ====================
    
    def pick_object(self, object_pos: np.ndarray,
                   approach_height: float = 0.1) -> dict:
        """拾取物体"""
        return self.task_executor.pick_object(object_pos, approach_height)
    
    def place_object(self, place_pos: np.ndarray,
                    release_height: float = 0.05) -> dict:
        """放置物体"""
        return self.task_executor.place_object(place_pos, release_height)
    
    # ==================== 任务18-19: 堆叠和分拣 ====================
    
    def stack_objects(self, object_positions: list, stack_height: float = 0.04) -> dict:
        """堆叠物体"""
        return self.task_executor.stack_objects(object_positions, stack_height)
    
    def sort_objects(self, objects: list, target_zones: list) -> dict:
        """分拣物体"""
        return self.task_executor.sort_objects(objects, target_zones)
    
    # ==================== 任务20: 轨迹记录 ====================
    
    def record_trajectory(self, qpos_list: list, record_force: bool = True) -> list:
        """记录轨迹"""
        for i, qpos in enumerate(qpos_list):
            force = self.force_estimation()["total_force"] if record_force else 0.0
            self.trajectory_recorder.record(qpos, force, i * 0.01)
        return self.trajectory_recorder.get_trajectory()
    
    # ==================== 任务21: 碰撞检测 ====================
    
    def collision_detection(self) -> dict:
        """碰撞检测"""
        return self.collision_detector.detect_collision(self.data)
    
    # ==================== 任务22: 阻抗控制 ====================
    
    def impedance_control(self, target_pos: np.ndarray,
                         target_orient: Optional[np.ndarray] = None,
                         K: Optional[np.ndarray] = None,
                         B: Optional[np.ndarray] = None):
        """阻抗控制"""
        return self.impedance_controller.impedance_control(
            self.data, target_pos, target_orient, K, B
        )
    
    # ==================== 新增: 滑移检测 ====================
    
    def slip_detection(self, force_history: list, threshold: float = 0.1) -> dict:
        """滑移检测"""
        force_data = self.force_estimation()
        return self.slip_detector.detect_slip(force_data)
    
    # ==================== 新增: 自适应阻抗控制 ====================
    
    def adaptive_impedance(self, target_pos: np.ndarray,
                          phase: str = "approach",
                          force_error: float = 0.0):
        """自适应阻抗控制"""
        return self.impedance_controller.adaptive_impedance(
            self.data, target_pos, phase, force_error
        )
    
    # ==================== 新增: 力基接触分类 ====================
    
    def contact_classifier(self) -> dict:
        """力基接触分类"""
        force_data = self.force_estimation()
        slip_data = self.slip_detector.detect_slip(force_data)
        return self.contact_classifier.classify(force_data, slip_data)
    
    # ==================== 任务23: 视觉伺服 ====================
    
    def visual_servoing(self, target_pixel: np.ndarray,
                       camera_matrix: np.ndarray,
                       gain: float = 0.5):
        """视觉伺服控制"""
        return self.impedance_controller.visual_servoing(
            self.data, target_pixel, camera_matrix,
            self.data.qpos[:7].copy(), gain
        )
    
    # ==================== 任务24: 技能学习 ====================
    
    def skill_learning(self, demonstrations: list) -> dict:
        """技能学习 (简化版)"""
        if not demonstrations:
            return {"success": False, "error": "No demonstrations"}
        
        # 统计演示数据
        avg_force = np.mean([d.get("force", 0) for d in demonstrations])
        avg_time = np.mean([d.get("time", 0) for d in demonstrations])
        
        return {
            "success": True,
            "num_demonstrations": len(demonstrations),
            "avg_force": avg_force,
            "avg_time": avg_time
        }
    
    # ==================== 任务25: 任务编排 ====================
    
    def task_orchestration(self, task_sequence: list) -> dict:
        """任务编排"""
        return self.task_executor.task_orchestration(task_sequence)
    
    # ==================== 辅助方法 ====================
    
    def render_frame(self) -> np.ndarray:
        """渲染当前帧"""
        mujoco.mj_updateVisual(self.model, self.data)
        self.renderer.update_scene(self.data)
        return self.renderer.render()
    
    def get_end_effector_pos(self) -> np.ndarray:
        """获取末端执行器位置"""
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "grip")
        if site_id < 0:
            site_id = 0
        return self.data.site_xpos[site_id].copy()
    
    def move_to_home(self):
        """移动到home位置"""
        self.set_joint_positions(self.HOME_QPOS)

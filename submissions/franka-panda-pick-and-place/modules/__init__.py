"""Aegis Franka Panda Smart Manipulation - 模块化架构

模块:
    - types: 数据结构定义
    - kinematics: 运动学求解
    - trajectory: 轨迹规划
    - control: 控制算法
    - grasp: 抓取规划与力控制
    - task: 任务执行
    - utils: 工具函数
"""

from .types import JointState, CartesianPose, GraspPlan, TrajectoryPoint
from .kinematics import KinematicsSolver
from .trajectory import TrajectoryPlanner
from .control import ImpedanceController
from .grasp import ForceEstimator, SlipDetector, ContactClassifier, GraspPlanner
from .task import TaskExecutor
from .utils import CollisionDetector, WorkspaceAnalyzer, TrajectoryRecorder

__all__ = [
    "JointState", "CartesianPose", "GraspPlan", "TrajectoryPoint",
    "KinematicsSolver", "TrajectoryPlanner", "ImpedanceController",
    "ForceEstimator", "SlipDetector", "ContactClassifier", "GraspPlanner",
    "TaskExecutor", "CollisionDetector", "WorkspaceAnalyzer", "TrajectoryRecorder"
]

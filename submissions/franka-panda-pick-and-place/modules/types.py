"""Aegis Franka Panda Smart Manipulation - 数据结构定义"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class JointState:
    """关节状态"""
    positions: np.ndarray
    velocities: np.ndarray = field(default_factory=lambda: np.zeros(7))
    accelerations: np.ndarray = field(default_factory=lambda: np.zeros(7))


@dataclass
class CartesianPose:
    """笛卡尔空间位姿"""
    position: np.ndarray  # [x, y, z]
    orientation: np.ndarray  # 4元数 [w, x, y, z]


@dataclass
class GraspPlan:
    """抓取规划"""
    approach_pos: np.ndarray
    grasp_pos: np.ndarray
    lift_pos: np.ndarray
    approach_quat: np.ndarray
    grasp_width: float


@dataclass
class TrajectoryPoint:
    """轨迹点"""
    time: float
    position: np.ndarray
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(7))
    acceleration: np.ndarray = field(default_factory=lambda: np.zeros(7))


__all__ = ["JointState", "CartesianPose", "GraspPlan", "TrajectoryPoint"]

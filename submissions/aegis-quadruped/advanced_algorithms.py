#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aegis四足机器人 - 高级控制算法
包含MPC、CPG、阻抗控制、RL自适应算法
"""
import numpy as np
from typing import Tuple, List, Optional


class SimplifiedMPC:
    """
    简化模型预测控制 (Model Predictive Control)
    用于轨迹优化和步态规划
    """
    
    def __init__(self, horizon: int = 10, dt: float = 0.002):
        """
        Args:
            horizon: 预测步数
            dt: 时间步长
        """
        self.horizon = horizon
        self.dt = dt
        self.Q = np.diag([10.0, 10.0, 5.0])  # 状态权重
        self.R = np.diag([0.1, 0.1, 0.1])     # 控制权重
        
    def predict_state(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """
        预测下一状态
        
        Args:
            state: 当前状态 [x, y, z]
            action: 控制输入 [vx, vy, vz]
        
        Returns:
            预测的下一状态
        """
        # 简单的运动学模型
        return state + action * self.dt
    
    def optimize(self, current_state: np.ndarray, target_state: np.ndarray) -> np.ndarray:
        """
        优化控制序列
        
        Args:
            current_state: 当前状态
            target_state: 目标状态
        
        Returns:
            最优控制动作
        """
        # 简化的优化：使用梯度下降
        best_action = np.zeros(3)
        best_cost = float('inf')
        
        for _ in range(10):  # 迭代次数
            # 随机采样动作
            action = np.random.randn(3) * 0.1
            
            # 预测轨迹
            total_cost = 0
            state = current_state.copy()
            for _ in range(self.horizon):
                state = self.predict_state(state, action)
                # 计算代价
                error = state - target_state
                cost = error.T @ self.Q @ error + action.T @ self.R @ action
                total_cost += cost
            
            if total_cost < best_cost:
                best_cost = total_cost
                best_action = action
        
        return best_action


class CPGController:
    """
    中央模式发生器 (Central Pattern Generator)
    用于节律性运动控制
    """
    
    def __init__(self, frequency: float = 3.0, phase_offsets: Optional[List[float]] = None):
        """
        Args:
            frequency: 步态频率 (Hz)
            phase_offsets: 各腿相位偏移 [FL, FR, RL, RR]
        """
        self.frequency = frequency
        self.phase_offsets = phase_offsets or [0.0, 0.5, 0.5, 0.0]
        self.phase = 0.0
        
    def update(self, dt: float):
        """更新相位"""
        self.phase += self.frequency * dt * 2 * np.pi
        self.phase %= 2 * np.pi
        
    def get_leg_output(self, leg_idx: int) -> Tuple[float, float]:
        """
        获取指定腿的输出
        
        Args:
            leg_idx: 腿索引 (0-3)
        
        Returns:
            (swing, stance) - 摆动和支撑信号
        """
        # 计算相位
        phase = (self.phase + self.phase_offsets[leg_idx] * 2 * np.pi) % (2 * np.pi)
        
        # 摆动信号：正弦波
        swing = 0.5 * (1 + np.sin(phase))
        
        # 支撑信号：反相
        stance = 0.5 * (1 - np.sin(phase))
        
        return swing, stance
    
    def get_all_legs(self) -> List[Tuple[float, float]]:
        """获取所有腿的输出"""
        return [self.get_leg_output(i) for i in range(4)]


class ImpedanceController:
    """
    阻抗控制 (Impedance Control)
    用于柔顺交互
    """
    
    def __init__(self, stiffness: float = 100.0, damping: float = 10.0, mass: float = 1.0):
        """
        Args:
            stiffness: 刚度系数 (N/m)
            damping: 阻尼系数 (N·s/m)
            mass: 质量 (kg)
        """
        self.stiffness = stiffness
        self.damping = damping
        self.mass = mass
        
    def compute_force(self, pos: np.ndarray, vel: np.ndarray, target_pos: np.ndarray, 
                      target_vel: Optional[np.ndarray] = None) -> np.ndarray:
        """
        计算阻抗力
        
        Args:
            pos: 当前位置
            vel: 当前速度
            target_vel: 目标速度
        
        Returns:
            计算得到的力
        """
        if target_vel is None:
            target_vel = np.zeros_like(vel)
        
        # 位置误差
        pos_error = target_pos - pos
        
        # 速度误差
        vel_error = target_vel - vel
        
        # 阻抗控制律: F = K * (x_d - x) - D * (v_d - v)
        force = self.stiffness * pos_error + self.damping * vel_error
        
        return force
    
    def set_stiffness(self, stiffness: float):
        """动态调整刚度"""
        self.stiffness = max(10.0, min(500.0, stiffness))


class RLAdaptiveController:
    """
    RL自适应控制器 (RL-inspired Adaptive Control)
    在线学习和适应
    """
    
    def __init__(self, learning_rate: float = 0.01, exploration_rate: float = 0.1):
        """
        Args:
            learning_rate: 学习率
            exploration_rate: 探索率
        """
        self.learning_rate = learning_rate
        self.exploration_rate = exploration_rate
        self.q_table = {}  # 简化的Q表
        self.history = []
        
    def get_state_key(self, state: np.ndarray) -> str:
        """将状态离散化为键"""
        # 简单的离散化
        discrete = tuple((state * 10).astype(int))
        return str(discrete)
    
    def get_action(self, state: np.ndarray) -> np.ndarray:
        """
        根据状态选择动作
        
        Args:
            state: 当前状态
        
        Returns:
            选择的动作
        """
        state_key = self.get_state_key(state)
        
        # ε-贪心策略
        if np.random.random() < self.exploration_rate:
            # 探索：随机动作
            action = np.random.randn(3) * 0.1
        else:
            # 利用：选择最佳动作
            if state_key in self.q_table:
                action = self.q_table[state_key]
            else:
                action = np.zeros(3)
        
        return action
    
    def update(self, state: np.ndarray, action: np.ndarray, reward: float, 
               next_state: np.ndarray):
        """
        更新Q值
        
        Args:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一状态
        """
        state_key = self.get_state_key(state)
        next_state_key = self.get_state_key(next_state)
        
        # 获取当前Q值
        current_q = self.q_table.get(state_key, np.zeros(3))
        
        # 获取下一状态的最大Q值
        next_q = self.q_table.get(next_state_key, np.zeros(3))
        max_next_q = np.max(next_q) if len(next_q) > 0 else 0
        
        # Q学习更新: Q(s,a) = Q(s,a) + α * (r + γ * max(Q(s',a')) - Q(s,a))
        gamma = 0.99  # 折扣因子
        td_error = reward + gamma * max_next_q - np.max(current_q)
        
        # 更新Q值
        self.q_table[state_key] = current_q + self.learning_rate * td_error
        
        # 记录历史
        self.history.append({
            "state": state.copy(),
            "action": action.copy(),
            "reward": reward,
            "td_error": float(td_error),
        })
        
        # 衰减探索率
        self.exploration_rate *= 0.999


def demo_algorithms():
    """演示所有算法"""
    print("=" * 60)
    print("  Aegis Quadruped - Advanced Algorithms Demo")
    print("=" * 60)
    
    # 1. MPC演示
    print("\n📊 1. Model Predictive Control (MPC)")
    mpc = SimplifiedMPC(horizon=10)
    current = np.array([0.0, 0.0, 0.2])
    target = np.array([1.0, 0.0, 0.2])
    action = mpc.optimize(current, target)
    print(f"   当前位置: {current}")
    print(f"   目标位置: {target}")
    print(f"   优化动作: {action}")
    
    # 2. CPG演示
    print("\n🦵 2. Central Pattern Generator (CPG)")
    cpg = CPGController(frequency=3.0)
    cpg.update(0.1)  # 100ms
    legs = cpg.get_all_legs()
    for i, (swing, stance) in enumerate(legs):
        leg_name = ["FL", "FR", "RL", "RR"][i]
        print(f"   {leg_name}: swing={swing:.3f}, stance={stance:.3f}")
    
    # 3. 阻抗控制演示
    print("\n🔧 3. Impedance Control")
    imp = ImpedanceController(stiffness=100, damping=10)
    pos = np.array([0.5, 0.0, 0.1])
    vel = np.array([0.1, 0.0, 0.0])
    target = np.array([0.6, 0.0, 0.15])
    force = imp.compute_force(pos, vel, target)
    print(f"   当前位置: {pos}")
    print(f"   目标位置: {target}")
    print(f"   计算力: {force}")
    
    # 4. RL自适应演示
    print("\n🧠 4. RL-Adaptive Control")
    rl = RLAdaptiveController(learning_rate=0.01)
    state = np.array([0.0, 0.0, 0.2])
    action = rl.get_action(state)
    reward = 1.0  # 模拟奖励
    next_state = state + action * 0.1
    rl.update(state, action, reward, next_state)
    print(f"   状态: {state}")
    print(f"   动作: {action}")
    print(f"   奖励: {reward}")
    print(f"   Q表大小: {len(rl.q_table)}")
    
    print("\n" + "=" * 60)
    print("  ✅ All algorithms demonstrated successfully!")
    print("=" * 60)


if __name__ == "__main__":
    demo_algorithms()

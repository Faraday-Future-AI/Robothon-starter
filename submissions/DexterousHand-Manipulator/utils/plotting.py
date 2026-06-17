import numpy as np
import matplotlib.pyplot as plt

def plot_joint_trajectories(timesteps, joint_positions):
    """绘制关节轨迹"""
    fig, axs = plt.subplots(3, 1, figsize=(10, 8))
    
    # 底座位置
    axs[0].plot(timesteps, joint_positions[:, 0], label='X')
    axs[0].plot(timesteps, joint_positions[:, 1], label='Y')
    axs[0].plot(timesteps, joint_positions[:, 2], label='Z')
    axs[0].set_title('Base Position')
    axs[0].legend()
    
    # 关节角度
    axs[1].plot(timesteps, joint_positions[:, 3], label='Forearm')
    axs[1].plot(timesteps, joint_positions[:, 4], label='Palm')
    axs[1].set_title('Joint Angles')
    axs[1].legend()
    
    # 大拇指关节
    axs[2].plot(timesteps, joint_positions[:, 5], label='Thumb 1')
    axs[2].plot(timesteps, joint_positions[:, 6], label='Thumb 2')
    axs[2].plot(timesteps, joint_positions[:, 7], label='Thumb 3')
    axs[2].set_title('Thumb Joints')
    axs[2].legend()
    
    plt.tight_layout()
    plt.savefig('data/joint_trajectories.png')
    
def plot_object_position(timesteps, object_positions):
    """绘制物体位置"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(timesteps, object_positions[:, 0], label='X')
    ax.plot(timesteps, object_positions[:, 1], label='Y')
    ax.plot(timesteps, object_positions[:, 2], label='Z')
    ax.set_title('Object Position')
    ax.legend()
    ax.grid(True)
    
    plt.savefig('data/object_position.png')
    
def plot_actuator_forces(timesteps, actuator_forces):
    """绘制执行器力"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 只绘制前几个执行器
    for i in range(min(6, actuator_forces.shape[1])):
        ax.plot(timesteps, actuator_forces[:, i], label=f'Actuator {i}')
    
    ax.set_title('Actuator Forces')
    ax.legend()
    ax.grid(True)
    
    plt.savefig('data/actuator_forces.png')
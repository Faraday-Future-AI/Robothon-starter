"""
FFAI Robothon Summer 2026 - Dexterous Hand Demonstration

演示多指灵巧手抓取多种物体，包含实时力反馈可视化和物体搬运任务
"""

import numpy as np
import mujoco
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import os
from PIL import Image, ImageDraw, ImageFont

class DexterousHandDemo:
    def __init__(self):
        # 加载模型
        self.model = mujoco.MjModel.from_xml_path('sim/scene.xml')
        self.data = mujoco.MjData(self.model)
        
        # 控制器
        from sim.controller import AdaptiveForceController, GraspPlanner
        self.controller = AdaptiveForceController()
        self.grasp_planner = GraspPlanner()
        
        # 物体类型列表
        self.object_types = ['sphere', 'box', 'cylinder']
        self.object_names = ['球体', '立方体', '圆柱体']
        self.current_object_idx = 0
        
        # 任务配置
        self.task_sequence = ['grasp', 'hold', 'move', 'release']
        self.task_names = ['抓取', '保持', '移动', '释放']
        self.task_durations = [6, 8, 12, 4]  # 每个任务阶段时长
        
        # 移动目标位置
        self.target_positions = np.array([
            [0.12, 0.08, 0.5],    # 初始位置
            [-0.05, -0.1, 0.55],  # 目标位置1
            [-0.1, 0.15, 0.48],   # 目标位置2
        ])
        
        # 数据记录
        self.time_history = []
        self.finger_angles_history = []
        self.finger_forces_history = []
        self.object_pos_history = []
        self.task_phases = []
        self.current_object_history = []
        
        # 当前移动进度
        self.move_progress = 0.0
        
        print(f"===== 灵巧手演示系统 v2.0 =====")
        print(f"参与者UUID: 940b0d71-fe53-4c6d-95f1-75815dd78881")
        print(f"模型关节数: {self.model.nq}")
        print(f"执行器数: {self.model.nu}")
        print(f"传感器数: {self.model.nsensor}")
        print(f"抓取物体类型: {self.object_types}")
        print(f"任务序列: {self.task_names}")
        print("==============================\n")
    
    def run_simulation(self, duration=180):
        """运行仿真"""
        print(f"开始仿真，时长: {duration}秒")
        
        sim_fps = 500
        n_steps = duration * sim_fps
        
        # 初始化渲染器
        renderer = mujoco.Renderer(self.model, height=480, width=640)
        
        # 记录帧用于视频生成
        frames = []
        frame_interval = sim_fps // 30  # 30fps视频
        
        for step in range(n_steps):
            t = step / sim_fps
            
            # 获取当前任务阶段
            cycle_time = t % sum(self.task_durations)
            phase_idx = self._get_phase_idx(cycle_time)
            
            # 根据时间切换抓取物体
            cycle_idx = int(t // sum(self.task_durations))
            self.current_object_idx = cycle_idx % len(self.object_types)
            
            # 获取手指关节状态
            finger_qpos = self.data.qpos[:15]
            finger_qvel = self.data.qvel[:15]
            
            # 获取力传感器数据（5个手指 x 3维力）
            force_data = self.data.sensordata[5:20].reshape(5, 3)
            
            # 获取物体位置
            obj_pos = self._get_object_position()
            
            # 根据阶段和物体类型计算控制
            control = self._compute_control(finger_qpos, finger_qvel, force_data, phase_idx, obj_pos)
            
            # 设置控制量
            self.data.ctrl[:15] = control
            
            # 执行仿真步
            mujoco.mj_step(self.model, self.data)
            
            # 更新移动进度
            if phase_idx == 2:  # 移动阶段
                self.move_progress = (cycle_time - sum(self.task_durations[:2])) / self.task_durations[2]
            
            # 记录数据
            if step % 10 == 0:
                self._record_data(t, finger_qpos, force_data, obj_pos, phase_idx)
            
            # 渲染帧（添加UI叠加）
            if step % frame_interval == 0:
                renderer.update_scene(self.data, camera=-1)
                frame = renderer.render()
                frame_with_ui = self._add_ui_overlay(frame, t, phase_idx, force_data)
                frames.append(frame_with_ui)
            
            # 进度输出
            if (step + 1) % (n_steps // 10) == 0:
                progress = 100 * (step + 1) // n_steps
                print(f"进度: {step+1}/{n_steps} ({progress}%)")
        
        # 保存视频
        self._save_video(frames)
        
        # 生成力反馈图表
        self._generate_force_plots()
        
        print("\n===== 仿真完成 =====")
        print(f"记录帧数: {len(frames)}")
        print(f"视频时长: {len(frames)/30:.1f}秒")
        print(f"数据点数: {len(self.time_history)}")
    
    def _get_phase_idx(self, cycle_time):
        """获取当前任务阶段"""
        cumulative = 0
        for i, duration in enumerate(self.task_durations):
            cumulative += duration
            if cycle_time < cumulative:
                return i
        return 0
    
    def _get_object_position(self):
        """获取当前物体位置"""
        obj_name = f'obj_{self.object_types[self.current_object_idx]}_joint'
        for i in range(self.model.nq):
            if self.model.joint(i).name == obj_name:
                return self.data.qpos[i:i+3]
        return np.zeros(3)
    
    def _compute_control(self, qpos, qvel, forces, phase_idx, obj_pos):
        """根据阶段计算控制量"""
        # 使用平滑的PD控制参数
        kp = 0.6
        kd = 5.0
        
        # 根据物体类型获取目标抓取角度
        target_angles = self._get_target_angles(self.current_object_idx)
        
        if phase_idx == 0:  # 抓取
            # 平滑位置控制到抓取状态
            error = target_angles - qpos
            control = kp * error - kd * qvel
            
        elif phase_idx == 1:  # 保持 - 自适应力控制
            # 使用自适应力控制维持稳定抓取
            control = self.controller.compute_control(qpos, qvel, forces)
            
        elif phase_idx == 2:  # 移动
            # 混合控制：保持抓取力的同时调整手指角度
            # 基于物体位置动态调整抓取姿态
            target_adjusted = target_angles * (1 + 0.1 * np.sin(self.move_progress * np.pi))
            error = target_adjusted - qpos
            force_control = self.controller.compute_control(qpos, qvel, forces)
            control = 0.7 * (kp * error - kd * qvel) + 0.3 * force_control
            
        else:  # 释放
            # 回到张开状态
            target = np.zeros(15)
            error = target - qpos
            control = kp * error - kd * qvel
        
        # 力矩限制
        return np.clip(control, -8.0, 8.0)
    
    def _get_target_angles(self, object_idx):
        """根据物体类型获取目标抓取角度"""
        object_type = self.object_types[object_idx]
        
        if object_type == 'sphere':
            return np.array([
                0.35, 0.75, 0.45,   # 大拇指
                0.55, 0.75, 0.45,   # 食指
                0.55, 0.75, 0.45,   # 中指
                0.45, 0.65, 0.35,   # 无名指
                0.25, 0.35, 0.2     # 小指
            ])
        elif object_type == 'box':
            return np.array([
                0.45, 0.9, 0.55,    # 大拇指
                0.7, 0.9, 0.55,     # 食指
                0.7, 0.9, 0.55,     # 中指
                0.55, 0.7, 0.45,    # 无名指
                0.15, 0.25, 0.1     # 小指
            ])
        elif object_type == 'cylinder':
            return np.array([
                0.5, 1.0, 0.6,      # 大拇指
                0.8, 1.0, 0.6,      # 食指
                0.25, 0.35, 0.15,   # 中指
                0.15, 0.25, 0.1,    # 无名指
                0.1, 0.15, 0.05     # 小指
            ])
        else:
            return np.zeros(15)
    
    def _add_ui_overlay(self, frame, t, phase_idx, forces):
        """添加UI覆盖层"""
        img = Image.fromarray(frame)
        draw = ImageDraw.Draw(img)
        
        # 使用内置字体
        font_size = 14
        
        # 背景半透明框
        draw.rectangle([10, 10, 200, 120], fill=(0, 0, 0, 180))
        
        # 时间显示
        draw.text((20, 20), f"时间: {t:.1f}s", fill=(255, 255, 255))
        
        # 当前物体
        draw.text((20, 40), f"物体: {self.object_names[self.current_object_idx]}", fill=(255, 255, 255))
        
        # 当前任务阶段
        task_color = [(255, 255, 0), (0, 255, 0), (0, 255, 255), (255, 0, 0)]
        draw.text((20, 60), f"任务: {self.task_names[phase_idx]}", fill=task_color[phase_idx])
        
        # 力反馈条
        finger_names = ['拇', '食', '中', '无', '小']
        force_mags = np.linalg.norm(forces, axis=1)
        max_force = 5.0
        
        for i in range(5):
            force_ratio = min(1.0, force_mags[i] / max_force)
            bar_height = max(1, int(30 * force_ratio))
            r = int(255 * (1 - force_ratio))
            g = int(255 * force_ratio)
            color = (r, g, 0)
            draw.rectangle([20 + i * 35, 115 - bar_height, 20 + i * 35 + 25, 115], fill=color)
            draw.text((22 + i * 35, 118), finger_names[i], fill=(255, 255, 255))
        
        return np.array(img)
    
    def _record_data(self, t, angles, forces, obj_pos, phase_idx):
        """记录仿真数据"""
        self.time_history.append(t)
        self.finger_angles_history.append(angles.copy())
        self.finger_forces_history.append(np.linalg.norm(forces, axis=1).copy())
        self.object_pos_history.append(obj_pos.copy())
        self.task_phases.append(phase_idx)
        self.current_object_history.append(self.current_object_idx)
    
    def _save_video(self, frames):
        """保存视频"""
        import imageio
        
        os.makedirs('data', exist_ok=True)
        output_path = 'data/demo_video.mp4'
        
        writer = imageio.get_writer(output_path, fps=30, codec='libx264', quality=9)
        for frame in frames:
            writer.append_data(frame)
        writer.close()
        
        print(f"视频保存到: {output_path}")
    
    def _generate_force_plots(self):
        """生成力反馈可视化图表"""
        os.makedirs('data', exist_ok=True)
        
        # 转换为numpy数组
        time_array = np.array(self.time_history)
        forces_array = np.array(self.finger_forces_history)
        phases_array = np.array(self.task_phases)
        obj_pos_array = np.array(self.object_pos_history)
        
        # 创建图表
        fig = plt.figure(figsize=(14, 10))
        
        # 力反馈曲线图
        ax1 = fig.add_subplot(311)
        finger_names = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']
        colors = ['r', 'g', 'b', 'm', 'c']
        
        for i in range(5):
            ax1.plot(time_array, forces_array[:, i], label=finger_names[i], color=colors[i], linewidth=1.5)
        
        # 添加阶段标注
        phase_colors = ['yellow', 'green', 'cyan', 'red']
        phase_start = 0
        cycle_duration = sum(self.task_durations)
        n_cycles = int(time_array[-1] // cycle_duration) + 1
        
        for cycle in range(n_cycles):
            phase_start = cycle * cycle_duration
            for i, duration in enumerate(self.task_durations):
                phase_end = phase_start + duration
                ax1.axvspan(phase_start, phase_end, facecolor=phase_colors[i], alpha=0.1)
                phase_start = phase_end
        
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Contact Force (N)')
        ax1.set_title('Five-Finger Contact Force Feedback')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 物体位置轨迹图
        ax2 = fig.add_subplot(312)
        ax2.plot(time_array, obj_pos_array[:, 0], label='X', color='r')
        ax2.plot(time_array, obj_pos_array[:, 1], label='Y', color='g')
        ax2.plot(time_array, obj_pos_array[:, 2], label='Z', color='b')
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Position (m)')
        ax2.set_title('Object Position Trajectory')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 力分布热力图
        ax3 = fig.add_subplot(313)
        im = ax3.imshow(forces_array.T, aspect='auto', extent=[0, time_array[-1], 0, 5], 
                        cmap=cm.jet, interpolation='bilinear')
        ax3.set_xlabel('Time (s)')
        ax3.set_ylabel('Finger Index')
        ax3.set_title('Force Distribution Heatmap')
        ax3.set_yticks([0.5, 1.5, 2.5, 3.5, 4.5])
        ax3.set_yticklabels(finger_names)
        plt.colorbar(im, ax=ax3, label='Force (N)')
        
        plt.tight_layout()
        plt.savefig('data/force_feedback_plot.png', dpi=150)
        print(f"力反馈图表保存到: data/force_feedback_plot.png")
        
        # 保存统计数据
        stats = {
            'time': time_array,
            'finger_angles': np.array(self.finger_angles_history),
            'finger_forces': forces_array,
            'object_positions': obj_pos_array,
            'task_phases': phases_array,
            'current_object': np.array(self.current_object_history),
            'object_types': self.object_types,
            'task_names': self.task_names,
            'task_durations': self.task_durations,
            'uuid': '940b0d71-fe53-4c6d-95f1-75815dd78881'
        }
        np.save('data/simulation_stats.npy', stats)
        print(f"统计数据保存到: data/simulation_stats.npy")

if __name__ == '__main__':
    demo = DexterousHandDemo()
    demo.run_simulation()

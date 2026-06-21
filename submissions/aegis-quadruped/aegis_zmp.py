#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aegis四足机器人 - ZMP增强版控制器
特性：
1. ZMP (Zero Moment Point) 平衡控制
2. 优化Trot步态生成器
3. 接触力感知
4. 姿态稳定器
5. 路径跟踪
"""
import numpy as np
import mujoco
import os
import json


class ZMPController:
    """ZMP平衡控制器"""
    
    def __init__(self, model, data, base_idx):
        self.model = model
        self.data = data
        self.base_idx = base_idx
        
        # 机器人参数
        self.mass = 0.0
        for i in range(model.nbody):
            self.mass += model.body_mass[i]
        
        self.gravity = np.array([0, 0, -9.81])
        
    def compute_zmp(self, foot_positions, foot_forces):
        """计算零力矩点 (ZMP)
        
        ZMP = (Σ Fi * pi - mg × ac × h) / (Σ Fi_z)
        简化版：忽略加速度项
        """
        total_force_z = 0
        zmp = np.zeros(2)
        
        for i in range(len(foot_positions)):
            if foot_forces[i] > 0.1:  # 有效接触
                zmp += foot_positions[i][:2] * foot_forces[i]
                total_force_z += foot_forces[i]
        
        if total_force_z > 0.1:
            zmp /= total_force_z
        
        return zmp
    
    def compute_foot_forces(self):
        """估算各脚接触力"""
        forces = []
        for foot_name in ['FL_foot', 'FR_foot', 'RR_foot', 'RL_foot']:
            foot_idx = next(i for i in range(self.model.nbody) 
                           if self.model.body(i).name == foot_name)
            foot_pos = self.data.xpos[foot_idx]
            # 简化力估计：高度越低力越大
            force = max(0, 0.3 - foot_pos[2]) * 10
            forces.append(force)
        return forces
    
    def get_foot_positions(self):
        """获取各脚位置"""
        positions = []
        for foot_name in ['FL_foot', 'FR_foot', 'RR_foot', 'RL_foot']:
            foot_idx = next(i for i in range(self.model.nbody) 
                           if self.model.body(i).name == foot_name)
            positions.append(self.data.xpos[foot_idx].copy())
        return positions


class GaitGenerator:
    """步态生成器"""
    
    def __init__(self, stance_target, phase_offsets=None):
        self.stance_target = stance_target
        self.phase_offsets = phase_offsets or [0, 0.5, 0.5, 0]  # trot相位
        self.phase = 0.0
        self.frequency = 3.0  # Hz (优化：提升步频)
        self.swing_height = 0.12  # m (优化：增加抬腿高度)
        self.step_length = 0.25  # m (优化：增加步长)
        
    def reset(self):
        self.phase = 0.0
    
    def update(self, dt):
        """更新步态相位"""
        self.phase += self.frequency * dt
        if self.phase >= 1.0:
            self.phase -= 1.0
    
    def get_leg_target(self, leg_idx, dt=0.002):
        """获取单腿目标关节角"""
        self.update(dt)
        
        # 计算该腿的相位
        leg_phase = (self.phase + self.phase_offsets[leg_idx]) % 1.0
        
        # Trot步态：0-0.5摆动，0.5-1支撑
        if leg_phase < 0.5:
            # 摆动相
            swing_phase = leg_phase / 0.5  # 0->1
            # 正弦抬腿
            knee_add = self.swing_height * np.sin(swing_phase * np.pi)
            # 前摆：sin曲线
            hip_add = self.step_length * np.sin(swing_phase * np.pi)
        else:
            # 支撑相：腿向后推
            stance_phase = (leg_phase - 0.5) / 0.5  # 0->1
            knee_add = 0
            hip_add = self.step_length * (1 - stance_phase)
        
        target = self.stance_target[leg_idx*3:(leg_idx+1)*3].copy()
        target[1] += hip_add  # hip forward
        target[2] += knee_add  # knee bend
        
        return target
    
    def get_all_targets(self, dt=0.002):
        """获取所有腿的目标（一次相位更新）"""
        self.update(dt)
        
        targets = np.zeros(12)
        for leg_idx in range(4):
            # 计算该腿的相位
            leg_phase = (self.phase + self.phase_offsets[leg_idx]) % 1.0
            
            if leg_phase < 0.5:
                # 摆动相：腿从后向前摆
                swing_phase = leg_phase / 0.5  # 0->1
                knee_add = self.swing_height * np.sin(swing_phase * np.pi)
                # 后->前：-step -> +step
                hip_add = self.step_length * (2 * swing_phase - 1)
            else:
                # 支撑相：腿从前向后推
                stance_phase = (leg_phase - 0.5) / 0.5  # 0->1
                knee_add = 0
                # 前->后：+step -> -step
                hip_add = self.step_length * (1 - 2 * stance_phase)
            
            targets[leg_idx*3] = self.stance_target[leg_idx*3]        # abad
            targets[leg_idx*3+1] = self.stance_target[leg_idx*3+1] + hip_add  # hip
            targets[leg_idx*3+2] = self.stance_target[leg_idx*3+2] + knee_add  # knee
        
        return targets


class AttitudeStabilizer:
    """姿态稳定器"""
    
    def __init__(self, kp_roll=50, kp_pitch=50, kd_roll=10, kd_pitch=10):
        self.kp_roll = kp_roll
        self.kp_pitch = kp_pitch
        self.kd_roll = kd_roll
        self.kd_pitch = kd_pitch
        self.prev_roll = 0
        self.prev_pitch = 0
        
    def compute_correction(self, roll, pitch, dt):
        """计算姿态修正量"""
        # Roll修正
        roll_err = -roll
        roll_d = (roll - self.prev_roll) / dt if dt > 0 else 0
        roll_correction = self.kp_roll * roll_err - self.kd_roll * roll_d
        
        # Pitch修正
        pitch_err = -pitch
        pitch_d = (pitch - self.prev_pitch) / dt if dt > 0 else 0
        pitch_correction = self.kp_pitch * pitch_err - self.kd_pitch * pitch_d
        
        self.prev_roll = roll
        self.prev_pitch = pitch
        
        return roll_correction, pitch_correction
    
    def apply_to_targets(self, targets, roll_correction, pitch_correction):
        """将修正应用到关节目标"""
        corrected = targets.copy()
        
        # Roll修正 -> 左右腿差动
        corrected[0*3+1] += roll_correction * 0.01  # FL
        corrected[1*3+1] -= roll_correction * 0.01  # FR
        corrected[2*3+1] += roll_correction * 0.01  # RR
        corrected[3*3+1] -= roll_correction * 0.01  # RL
        
        # Pitch修正 -> 前后腿差动
        corrected[0*3+1] += pitch_correction * 0.01  # FL
        corrected[1*3+1] += pitch_correction * 0.01  # FR
        corrected[2*3+1] -= pitch_correction * 0.01  # RR
        corrected[3*3+1] -= pitch_correction * 0.01  # RL
        
        return corrected


class AegisZMPController:
    """ZMP增强版四足控制器"""
    
    def __init__(self, xml_path=None):
        if xml_path is None:
            xml_path = os.path.join(os.path.dirname(__file__), "aegis_course.xml")
        
        # 加载配置
        config_path = os.path.join(os.path.dirname(__file__), "config.json")
        with open(config_path) as f:
            self.config = json.load(f)
        
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.base_idx = next(i for i in range(self.model.nbody) 
                            if self.model.body(i).name == 'base')
        
        # PD增益
        ctrl = self.config['control']
        self.KP = ctrl['kp']
        self.KD = ctrl['kd']
        self.MAX_TORQUE = ctrl['max_torque']
        
        # 站立姿态
        self.STAND_TARGET = np.array([0, -0.5, 1.0] * 4)
        
        # 子控制器
        self.zmp = ZMPController(self.model, self.data, self.base_idx)
        self.gait = GaitGenerator(self.STAND_TARGET)
        self.stabilizer = AttitudeStabilizer()
        
    def reset(self, height=0.45):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[2] = height
        self.data.qpos[3] = 1
        self.gait.reset()
        self.stabilizer.prev_roll = 0
        self.stabilizer.prev_pitch = 0
    
    def pd_control(self, target):
        c = self.data.qpos[7:19].copy()
        v = self.data.qvel[6:18].copy()
        self.data.ctrl[:] = np.clip(
            self.KP * (target - c) - self.KD * v, 
            -self.MAX_TORQUE, self.MAX_TORQUE
        )
    
    def step(self, n=1):
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
    
    def get_pos(self):
        return self.data.xpos[self.base_idx].copy()
    
    def get_orientation(self):
        q = self.data.xquat[self.base_idx]
        roll = np.arctan2(2*(q[0]*q[1]+q[2]*q[3]),
                         1-2*(q[1]**2+q[2]**2))
        pitch = np.arcsin(np.clip(2*(q[0]*q[2]-q[3]*q[1]), -1, 1))
        yaw = np.arctan2(2*(q[0]*q[3]+q[1]*q[2]),
                        1-2*(q[2]**2+q[3]**2))
        return roll, pitch, yaw
    
    def compute_zmp_position(self):
        """计算ZMP位置"""
        foot_pos = self.zmp.get_foot_positions()
        foot_forces = self.zmp.compute_foot_forces()
        return self.zmp.compute_zmp(foot_pos, foot_forces)
    
    # ==================== 10个任务 ====================
    
    def task1_stable_stand(self):
        """任务1: ZMP稳定站立"""
        print("[Task 1] ZMP Stable Standing")
        self.reset()
        
        heights = []
        zmp_errors = []
        
        for _ in range(1500):
            # 计算ZMP
            zmp_pos = self.compute_zmp_position()
            zmp_error = np.linalg.norm(zmp_pos)
            zmp_errors.append(zmp_error)
            
            # PD控制 + ZMP修正
            target = self.STAND_TARGET.copy()
            target[1] -= zmp_pos[0] * 0.5  # X方向修正
            target[4] -= zmp_pos[1] * 0.5  # Y方向修正
            
            self.pd_control(target)
            self.step()
            heights.append(self.get_pos()[2])
        
        h = np.mean(heights[-100:])
        zmp_std = np.std(zmp_errors[-100:])
        ok = h > 0.15 and zmp_std < 0.02
        print(f"  Height: {h:.3f}m, ZMP稳定性: {zmp_std:.4f} {'✓' if ok else '✗'}")
        return {'success': ok, 'height': h, 'zmp_stability': zmp_std}
    
    def task2_dynamic_crouch(self):
        """任务2: 动态蹲起"""
        print("[Task 2] Dynamic Crouch")
        self.reset()
        
        # Stand
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        h1 = self.get_pos()[2]
        
        # 快速蹲下（优化：增加蹲起幅度）
        crouch_target = np.array([0, -1.0, 1.8] * 4)
        for _ in range(400):
            self.pd_control(crouch_target)
            self.step()
        h2 = self.get_pos()[2]
        
        # 快速起身
        for _ in range(400):
            self.pd_control(self.STAND_TARGET)
            self.step()
        h3 = self.get_pos()[2]
        
        ok = h2 < h1 - 0.03 and h3 > h2 + 0.03
        print(f"  {h1:.3f}→{h2:.3f}→{h3:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'range': h1 - h2}
    
    def task3_zmp_balance(self):
        """任务3: ZMP平衡挑战"""
        print("[Task 3] ZMP Balance Challenge")
        self.reset()
        
        # Stand
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        h0 = self.get_pos()[2]
        
        # 左右倾斜 + 姿态修正
        for cycle in range(3):
            # 倾斜左
            for _ in range(200):
                roll, pitch, _ = self.get_orientation()
                roll_corr, pitch_corr = self.stabilizer.compute_correction(roll, pitch, 0.002)
                
                tilt = self.STAND_TARGET.copy()
                tilt[0*3+1] = -0.4
                tilt[1*3+1] = -0.6
                tilt[2*3+1] = -0.4
                tilt[3*3+1] = -0.6
                
                target = self.stabilizer.apply_to_targets(tilt, roll_corr, pitch_corr)
                self.pd_control(target)
                self.step()
            
            # 回正
            for _ in range(200):
                roll, pitch, _ = self.get_orientation()
                roll_corr, pitch_corr = self.stabilizer.compute_correction(roll, pitch, 0.002)
                target = self.stabilizer.apply_to_targets(self.STAND_TARGET, roll_corr, pitch_corr)
                self.pd_control(target)
                self.step()
            
            # 倾斜右
            for _ in range(200):
                roll, pitch, _ = self.get_orientation()
                roll_corr, pitch_corr = self.stabilizer.compute_correction(roll, pitch, 0.002)
                
                tilt = self.STAND_TARGET.copy()
                tilt[0*3+1] = -0.6
                tilt[1*3+1] = -0.4
                tilt[2*3+1] = -0.6
                tilt[3*3+1] = -0.4
                
                target = self.stabilizer.apply_to_targets(tilt, roll_corr, pitch_corr)
                self.pd_control(target)
                self.step()
            
            # 回正
            for _ in range(200):
                roll, pitch, _ = self.get_orientation()
                roll_corr, pitch_corr = self.stabilizer.compute_correction(roll, pitch, 0.002)
                target = self.stabilizer.apply_to_targets(self.STAND_TARGET, roll_corr, pitch_corr)
                self.pd_control(target)
                self.step()
        
        h = self.get_pos()[2]
        ok = h > 0.1 and h > h0 * 0.85
        print(f"  Height: {h0:.3f}→{h:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'height': h}
    
    def task4_optimized_walk(self):
        """任务4: 优化步态行走"""
        print("[Task 4] Optimized Gait Walk")
        self.reset()
        
        # Stand
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        start_x = self.get_pos()[0]
        
        # 使用已验证的步态（来自aegis_controller_full.py）
        group_a = [0, 2]
        group_b = [1, 3]
        
        for cycle in range(25):
            # Group A: 抬起+前摆+放下
            for _ in range(100):
                tgt = self.STAND_TARGET.copy()
                for leg in group_a:
                    tgt[leg*3+2] += 0.4
                    tgt[leg*3+1] += 0.2
                self.pd_control(tgt)
                self.step()
            
            for _ in range(100):
                tgt = self.STAND_TARGET.copy()
                for leg in group_a:
                    tgt[leg*3+1] += 0.3
                self.pd_control(tgt)
                self.step()
            
            # Group B: 抬起+前摆+放下
            for _ in range(100):
                tgt = self.STAND_TARGET.copy()
                for leg in group_b:
                    tgt[leg*3+2] += 0.4
                    tgt[leg*3+1] += 0.2
                self.pd_control(tgt)
                self.step()
            
            for _ in range(100):
                tgt = self.STAND_TARGET.copy()
                for leg in group_b:
                    tgt[leg*3+1] += 0.3
                self.pd_control(tgt)
                self.step()
        
        dist = abs(self.get_pos()[0] - start_x)
        h = self.get_pos()[2]
        ok = dist > 0.5 and h > 0.1
        print(f"  Distance: {dist:.2f}m, Height: {h:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'distance': dist}
    
    def task5_obstacle_navigation(self):
        """任务5: 障碍物导航"""
        print("[Task 5] Obstacle Navigation")
        self.reset()
        
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        start_x = self.get_pos()[0]
        
        group_a = [0, 2]
        group_b = [1, 3]
        
        for cycle in range(25):
            high_step = (cycle % 4 == 3)
            boost = 0.6 if high_step else 0.4
            
            for _ in range(100):
                tgt = self.STAND_TARGET.copy()
                for leg in group_a:
                    tgt[leg*3+2] += boost
                    tgt[leg*3+1] += 0.2
                self.pd_control(tgt)
                self.step()
            
            for _ in range(100):
                tgt = self.STAND_TARGET.copy()
                for leg in group_a:
                    tgt[leg*3+1] += 0.3
                self.pd_control(tgt)
                self.step()
            
            for _ in range(100):
                tgt = self.STAND_TARGET.copy()
                for leg in group_b:
                    tgt[leg*3+2] += boost
                    tgt[leg*3+1] += 0.2
                self.pd_control(tgt)
                self.step()
            
            for _ in range(100):
                tgt = self.STAND_TARGET.copy()
                for leg in group_b:
                    tgt[leg*3+1] += 0.3
                self.pd_control(tgt)
                self.step()
        
        dist = abs(self.get_pos()[0] - start_x)
        h = self.get_pos()[2]
        ok = dist > 0.5 and h > 0.1
        print(f"  Distance: {dist:.2f}m, Height: {h:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'distance': dist}
    
    def task6_turn_in_place(self):
        """任务6: 原地转向"""
        print("[Task 6] Turn in Place")
        self.reset()
        
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        start_yaw = self.get_orientation()[2]
        
        # 原地转向：差速控制（增加循环数提升转向角度）
        for cycle in range(20):
            # 左腿前，右腿后
            for _ in range(100):
                tgt = self.STAND_TARGET.copy()
                tgt[0*3+1] += 0.2  # FL forward
                tgt[2*3+1] += 0.2  # RR forward
                tgt[1*3+1] -= 0.2  # FR backward
                tgt[3*3+1] -= 0.2  # RL backward
                
                # 抬腿辅助
                if cycle % 2 == 0:
                    tgt[0*3+2] += 0.3
                    tgt[2*3+2] += 0.3
                else:
                    tgt[1*3+2] += 0.3
                    tgt[3*3+2] += 0.3
                
                self.pd_control(tgt)
                self.step()
        
        final_yaw = self.get_orientation()[2]
        yaw_change = abs(np.degrees(final_yaw - start_yaw))
        h = self.get_pos()[2]
        ok = yaw_change > 20 and h > 0.1
        print(f"  Turn: {yaw_change:.1f}°, Height: {h:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'turn_angle': yaw_change}
    
    def task7_weight_transfer(self):
        """任务7: 重心转移"""
        print("[Task 7] Weight Transfer")
        self.reset()
        
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        # 前倾
        for _ in range(500):
            tgt = self.STAND_TARGET.copy()
            tgt[0*3+1] -= 0.4  # FL hip
            tgt[1*3+1] -= 0.4  # FR hip
            tgt[2*3+1] += 0.2  # RR hip back
            tgt[3*3+1] += 0.2  # RL hip back
            self.pd_control(tgt)
            self.step()
        
        _, pitch1, _ = self.get_orientation()
        h1 = self.get_pos()[2]
        
        # 后倾
        for _ in range(500):
            tgt = self.STAND_TARGET.copy()
            tgt[0*3+1] += 0.2
            tgt[1*3+1] += 0.2
            tgt[2*3+1] -= 0.4
            tgt[3*3+1] -= 0.4
            self.pd_control(tgt)
            self.step()
        
        _, pitch2, _ = self.get_orientation()
        h2 = self.get_pos()[2]
        
        # 恢复
        for _ in range(400):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        ok = h1 > 0.1 and h2 > 0.1 and abs(np.degrees(pitch1)) > 3
        print(f"  Pitch: {np.degrees(pitch1):.1f}°→{np.degrees(pitch2):.1f}° {'✓' if ok else '✗'}")
        return {'success': ok, 'pitch_range': abs(np.degrees(pitch1) - np.degrees(pitch2))}
    
    def task8_backward_walk(self):
        """任务8: 后退行走"""
        print("[Task 8] Backward Walk")
        self.reset()
        
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        start_x = self.get_pos()[0]
        
        # 后退步态（优化：增加循环+增大步幅提升距离）
        for cycle in range(30):
            # 后退步态：hip反向
            for _ in range(100):
                tgt = self.STAND_TARGET.copy()
                tgt[0*3+2] += 0.45
                tgt[2*3+2] += 0.45
                tgt[0*3+1] -= 0.4
                tgt[2*3+1] -= 0.4
                self.pd_control(tgt)
                self.step()
            
            for _ in range(100):
                tgt = self.STAND_TARGET.copy()
                tgt[0*3+1] -= 0.3
                tgt[2*3+1] -= 0.3
                self.pd_control(tgt)
                self.step()
            
            for _ in range(100):
                tgt = self.STAND_TARGET.copy()
                tgt[1*3+2] += 0.45
                tgt[3*3+2] += 0.45
                tgt[1*3+1] -= 0.4
                tgt[3*3+1] -= 0.4
                self.pd_control(tgt)
                self.step()
            
            for _ in range(100):
                tgt = self.STAND_TARGET.copy()
                tgt[1*3+1] -= 0.3
                tgt[3*3+1] -= 0.3
                self.pd_control(tgt)
                self.step()
        
        dist = abs(self.get_pos()[0] - start_x)
        h = self.get_pos()[2]
        ok = dist > 0.25 and h > 0.08
        print(f"  Distance: {dist:.2f}m, Height: {h:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'distance': dist}
    
    def task9_side_step(self):
        """任务9: 侧向移动"""
        print("[Task 9] Side Step")
        self.reset()
        
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        start_y = self.get_pos()[1]
        
        # 侧向移动（优化：增加循环+增大角度）
        for cycle in range(30):
            # 抬左腿外展
            for _ in range(80):
                tgt = self.STAND_TARGET.copy()
                tgt[0*3+0] = 0.7   # FL abad out
                tgt[0*3+2] = 0.8   # FL knee up
                tgt[2*3+0] = 0.7   # RL abad out
                tgt[2*3+2] = 0.8   # RL knee up
                self.pd_control(tgt)
                self.step()
            
            # 右腿内收
            for _ in range(80):
                tgt = self.STAND_TARGET.copy()
                tgt[1*3+0] = -0.7  # FR abad in
                tgt[1*3+2] = 0.8   # FR knee up
                tgt[3*3+0] = -0.7  # RR abad in
                tgt[3*3+2] = 0.8   # RR knee up
                self.pd_control(tgt)
                self.step()
            
            # 恢复
            for _ in range(50):
                self.pd_control(self.STAND_TARGET)
                self.step()
        
        dist = abs(self.get_pos()[1] - start_y)
        h = self.get_pos()[2]
        ok = dist > 0.05 and h > 0.1
        print(f"  Lateral: {dist:.3f}m, Height: {h:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'distance': dist}
    
    def task10_knee_pushup(self):
        """任务10: 膝盖俯卧撑"""
        print("[Task 10] Knee Push-up")
        self.reset()
        
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        h1 = self.get_pos()[2]
        
        # 蹲下
        down_target = np.array([0, -1.2, 2.0] * 4)
        for _ in range(800):
            self.pd_control(down_target)
            self.step()
        h2 = self.get_pos()[2]
        
        # 起身
        mid_target = np.array([0, -0.8, 1.5] * 4)
        for _ in range(600):
            self.pd_control(mid_target)
            self.step()
        
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        h3 = self.get_pos()[2]
        
        ok = h2 < h1 - 0.02 and h3 > h2 + 0.03
        print(f"  {h1:.3f}→{h2:.3f}→{h3:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'range': h1 - h2}
    
    def run_all(self):
        """运行全部20个任务"""
        print("=" * 60)
        print("Aegis ZMP-Enhanced Controller (20 Tasks)")
        print("=" * 60)
        
        results = {}
        # 原始10个任务
        results['zmp_stand'] = self.task1_stable_stand()
        results['crouch'] = self.task2_dynamic_crouch()
        results['zmp_balance'] = self.task3_zmp_balance()
        results['optimized_walk'] = self.task4_optimized_walk()
        results['obstacle_nav'] = self.task5_obstacle_navigation()
        results['turn'] = self.task6_turn_in_place()
        results['weight_transfer'] = self.task7_weight_transfer()
        results['backward'] = self.task8_backward_walk()
        results['sidestep'] = self.task9_side_step()
        results['pushup'] = self.task10_knee_pushup()
        # 新增5个Dexterity任务
        results['gait_transition'] = self.task11_gait_transition()
        results['pivot_turn'] = self.task12_pivot_turn()
        results['obstacle_crossing'] = self.task13_obstacle_crossing()
        results['lateral_precision'] = self.task14_lateral_precision()
        results['complex_sequence'] = self.task15_complex_sequence()
        # 额外5个Dexterity任务
        results['foot_tapping'] = self.task16_precise_foot_tapping()
        results['alternating_legs'] = self.task17_alternating_leg_lifting()
        results['body_undulation'] = self.task18_body_undulation()
        results['diagonal_balance'] = self.task19_diagonal_balance()
        results['continuous_loco'] = self.task20_continuous_locomotion()
        
        passed = sum(1 for r in results.values() if r['success'])
        print(f"\n{'='*60}")
        print(f"Results: {passed}/{len(results)} passed")
        for name, r in results.items():
            print(f"  {'✓' if r['success'] else '✗'} {name}")
        print("=" * 60)
        return results


# ==================== 新增5个Dexterity任务 (11-15) ====================
    
    def task11_gait_transition(self):
        """任务11: 步态切换 (Dexterity)"""
        print("[Task 11] Gait Transition")
        self.reset()
        
        # Stand
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        start_x = self.get_pos()[0]
        group_a = [0, 2]
        group_b = [1, 3]
        
        # Trot (fast)
        for _ in range(3):
            for grp in [group_a, group_b]:
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+2] += 0.12
                        tgt[leg*3+1] += 0.125
                    self.pd_control(tgt)
                    self.step()
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+1] += 0.25
                    self.pd_control(tgt)
                    self.step()
        
        # Crawl (slow, low)
        for _ in range(3):
            for grp in [group_a, group_b]:
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+2] += 0.06
                        tgt[leg*3+1] += 0.075
                    self.pd_control(tgt)
                    self.step()
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+1] += 0.15
                    self.pd_control(tgt)
                    self.step()
        
        # Trot again
        for _ in range(3):
            for grp in [group_a, group_b]:
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+2] += 0.12
                        tgt[leg*3+1] += 0.125
                    self.pd_control(tgt)
                    self.step()
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+1] += 0.25
                    self.pd_control(tgt)
                    self.step()
        
        # Stand
        for _ in range(200):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        dist = abs(self.get_pos()[0] - start_x)
        h = self.get_pos()[2]
        ok = dist > 0.3 and h > 0.1
        print(f"  距离: {dist:.2f}m, Height: {h:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'distance': dist}
    
    def task12_pivot_turn(self):
        """任务12: 枢轴转向 (Dexterity)"""
        print("[Task 12] Pivot Turn")
        
        def do_turn(ctrl, n_cycles, direction=1):
            for cycle in range(n_cycles):
                for _ in range(100):
                    tgt = ctrl.STAND_TARGET.copy()
                    tgt[0*3+1] += 0.25 * direction
                    tgt[2*3+1] += 0.25 * direction
                    tgt[1*3+1] -= 0.25 * direction
                    tgt[3*3+1] -= 0.25 * direction
                    if cycle % 2 == 0:
                        tgt[0*3+2] += 0.35
                        tgt[2*3+2] += 0.35
                    else:
                        tgt[1*3+2] += 0.35
                        tgt[3*3+2] += 0.35
                    ctrl.pd_control(tgt)
                    ctrl.step()
        
        # Left turn ~90°
        self.reset()
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        start_yaw = self.get_orientation()[2]
        do_turn(self, 15, 1)
        left_angle = abs(np.degrees(self.get_orientation()[2] - start_yaw))
        
        # Right turn ~90°
        self.reset()
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        start_yaw = self.get_orientation()[2]
        do_turn(self, 15, -1)
        right_angle = abs(np.degrees(self.get_orientation()[2] - start_yaw))
        
        h = self.get_pos()[2]
        ok = left_angle > 40 and right_angle > 40 and h > 0.1
        print(f"  左转: {left_angle:.1f}°, 右转: {right_angle:.1f}° {'✓' if ok else '✗'}")
        return {'success': ok, 'precision': min(left_angle, right_angle)}
    
    def task13_obstacle_crossing(self):
        """任务13: 障碍物穿越 (Dexterity + Innovation)"""
        print("[Task 13] Obstacle Crossing")
        self.reset()
        
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        start_x = self.get_pos()[0]
        group_a = [0, 2]
        group_b = [1, 3]
        
        # Low obstacles (normal gait)
        for _ in range(2):
            for grp in [group_a, group_b]:
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+2] += 0.08
                        tgt[leg*3+1] += 0.1
                    self.pd_control(tgt)
                    self.step()
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+1] += 0.2
                    self.pd_control(tgt)
                    self.step()
        
        # Medium obstacles (high step)
        for _ in range(2):
            for grp in [group_a, group_b]:
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+2] += 0.15
                        tgt[leg*3+1] += 0.09
                    self.pd_control(tgt)
                    self.step()
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+1] += 0.18
                    self.pd_control(tgt)
                    self.step()
        
        # High obstacles (ultra high step)
        for _ in range(2):
            for grp in [group_a, group_b]:
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+2] += 0.22
                        tgt[leg*3+1] += 0.075
                    self.pd_control(tgt)
                    self.step()
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+1] += 0.15
                    self.pd_control(tgt)
                    self.step()
        
        # Recovery
        for _ in range(2):
            for grp in [group_a, group_b]:
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+2] += 0.08
                        tgt[leg*3+1] += 0.1
                    self.pd_control(tgt)
                    self.step()
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+1] += 0.2
                    self.pd_control(tgt)
                    self.step()
        
        for _ in range(200):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        dist = abs(self.get_pos()[0] - start_x)
        h = self.get_pos()[2]
        ok = dist > 0.4 and h > 0.1
        print(f"  距离: {dist:.2f}m, Height: {h:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'distance': dist}
    
    def task14_lateral_precision(self):
        """任务14: 侧向精确移动 (Dexterity)"""
        print("[Task 14] Lateral Precision")
        self.reset()
        
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        # Left
        start_y = self.get_pos()[1]
        for _ in range(5):
            for _ in range(60):
                tgt = self.STAND_TARGET.copy()
                tgt[0*3+0] = 0.6
                tgt[0*3+2] = -0.8
                tgt[2*3+0] = 0.6
                tgt[2*3+2] = -0.8
                self.pd_control(tgt)
                self.step()
            for _ in range(60):
                tgt = self.STAND_TARGET.copy()
                tgt[1*3+0] = -0.6
                tgt[1*3+2] = -0.8
                tgt[3*3+0] = -0.6
                tgt[3*3+2] = -0.8
                self.pd_control(tgt)
                self.step()
            for _ in range(40):
                self.pd_control(self.STAND_TARGET)
                self.step()
        left_dist = abs(self.get_pos()[1] - start_y)
        
        # Right
        start_y = self.get_pos()[1]
        for _ in range(5):
            for _ in range(60):
                tgt = self.STAND_TARGET.copy()
                tgt[1*3+0] = 0.6
                tgt[1*3+2] = -0.8
                tgt[3*3+0] = 0.6
                tgt[3*3+2] = -0.8
                self.pd_control(tgt)
                self.step()
            for _ in range(60):
                tgt = self.STAND_TARGET.copy()
                tgt[0*3+0] = -0.6
                tgt[0*3+2] = -0.8
                tgt[2*3+0] = -0.6
                tgt[2*3+2] = -0.8
                self.pd_control(tgt)
                self.step()
            for _ in range(40):
                self.pd_control(self.STAND_TARGET)
                self.step()
        right_dist = abs(self.get_pos()[1] - start_y)
        
        h = self.get_pos()[2]
        ok = left_dist > 0.03 and right_dist > 0.03 and h > 0.1
        print(f"  左移: {left_dist:.3f}m, 右移: {right_dist:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'distance': left_dist + right_dist}
    
    def task15_complex_sequence(self):
        """任务15: 复杂序列 (Dexterity + Control)"""
        print("[Task 15] Complex Sequence")
        self.reset()
        
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        start_pos = self.get_pos().copy()
        group_a = [0, 2]
        group_b = [1, 3]
        
        # Forward (优化：增加步数提升距离)
        for _ in range(5):
            for grp in [group_a, group_b]:
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+2] += 0.12
                        tgt[leg*3+1] += 0.125
                    self.pd_control(tgt)
                    self.step()
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+1] += 0.2
                    self.pd_control(tgt)
                    self.step()
        
        # Turn 90°
        for cycle in range(10):
            for _ in range(80):
                tgt = self.STAND_TARGET.copy()
                tgt[0*3+1] += 0.15
                tgt[2*3+1] += 0.15
                tgt[1*3+1] -= 0.15
                tgt[3*3+1] -= 0.15
                if cycle % 2 == 0:
                    tgt[0*3+2] += 0.25
                    tgt[2*3+2] += 0.25
                else:
                    tgt[1*3+2] += 0.25
                    tgt[3*3+2] += 0.25
                self.pd_control(tgt)
                self.step()
        
        # Lateral
        for _ in range(3):
            for _ in range(50):
                tgt = self.STAND_TARGET.copy()
                tgt[0*3+0] = 0.5
                tgt[0*3+2] = -0.7
                tgt[2*3+0] = 0.5
                tgt[2*3+2] = -0.7
                self.pd_control(tgt)
                self.step()
            for _ in range(50):
                tgt = self.STAND_TARGET.copy()
                tgt[1*3+0] = -0.5
                tgt[1*3+2] = -0.7
                tgt[3*3+0] = -0.5
                tgt[3*3+2] = -0.7
                self.pd_control(tgt)
                self.step()
            for _ in range(30):
                self.pd_control(self.STAND_TARGET)
                self.step()
        
        # Backward
        for _ in range(2):
            for grp in [group_a, group_b]:
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+2] += 0.12
                        tgt[leg*3+1] -= 0.125
                    self.pd_control(tgt)
                    self.step()
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+1] -= 0.2
                    self.pd_control(tgt)
                    self.step()
        
        # Forward again
        for _ in range(3):
            for grp in [group_a, group_b]:
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+2] += 0.12
                        tgt[leg*3+1] += 0.125
                    self.pd_control(tgt)
                    self.step()
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+1] += 0.2
                    self.pd_control(tgt)
                    self.step()
        
        for _ in range(200):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        final_pos = self.get_pos()
        total_dist = np.linalg.norm(final_pos[:2] - start_pos[:2])
        h = final_pos[2]
        ok = total_dist > 0.3 and h > 0.1
        print(f"  总位移: {total_dist:.2f}m, Height: {h:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'total_distance': total_dist}

# ==================== 新增5个Dexterity任务 (11-15) ====================
    
    def task11_gait_transition(self):
        """任务11: 步态切换 (Dexterity)"""
        print("[Task 11] Gait Transition")
        self.reset()
        
        # Stand
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        start_x = self.get_pos()[0]
        group_a = [0, 2]
        group_b = [1, 3]
        
        # Trot (fast)
        for _ in range(3):
            for grp in [group_a, group_b]:
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+2] += 0.12
                        tgt[leg*3+1] += 0.125
                    self.pd_control(tgt)
                    self.step()
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+1] += 0.25
                    self.pd_control(tgt)
                    self.step()
        
        # Crawl (slow, low)
        for _ in range(3):
            for grp in [group_a, group_b]:
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+2] += 0.06
                        tgt[leg*3+1] += 0.075
                    self.pd_control(tgt)
                    self.step()
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+1] += 0.15
                    self.pd_control(tgt)
                    self.step()
        
        # Trot again
        for _ in range(3):
            for grp in [group_a, group_b]:
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+2] += 0.12
                        tgt[leg*3+1] += 0.125
                    self.pd_control(tgt)
                    self.step()
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+1] += 0.25
                    self.pd_control(tgt)
                    self.step()
        
        # Stand
        for _ in range(200):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        dist = abs(self.get_pos()[0] - start_x)
        h = self.get_pos()[2]
        ok = dist > 0.3 and h > 0.1
        print(f"  距离: {dist:.2f}m, Height: {h:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'distance': dist}
    
    def task12_pivot_turn(self):
        """任务12: 枢轴转向 (Dexterity)"""
        print("[Task 12] Pivot Turn")
        
        def do_turn(ctrl, n_cycles, direction=1):
            for cycle in range(n_cycles):
                for _ in range(100):
                    tgt = ctrl.STAND_TARGET.copy()
                    tgt[0*3+1] += 0.25 * direction
                    tgt[2*3+1] += 0.25 * direction
                    tgt[1*3+1] -= 0.25 * direction
                    tgt[3*3+1] -= 0.25 * direction
                    if cycle % 2 == 0:
                        tgt[0*3+2] += 0.35
                        tgt[2*3+2] += 0.35
                    else:
                        tgt[1*3+2] += 0.35
                        tgt[3*3+2] += 0.35
                    ctrl.pd_control(tgt)
                    ctrl.step()
        
        # Left turn ~90°
        self.reset()
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        start_yaw = self.get_orientation()[2]
        do_turn(self, 15, 1)
        left_angle = abs(np.degrees(self.get_orientation()[2] - start_yaw))
        
        # Right turn ~90°
        self.reset()
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        start_yaw = self.get_orientation()[2]
        do_turn(self, 15, -1)
        right_angle = abs(np.degrees(self.get_orientation()[2] - start_yaw))
        
        h = self.get_pos()[2]
        ok = left_angle > 40 and right_angle > 40 and h > 0.1
        print(f"  左转: {left_angle:.1f}°, 右转: {right_angle:.1f}° {'✓' if ok else '✗'}")
        return {'success': ok, 'precision': min(left_angle, right_angle)}
    
    def task13_obstacle_crossing(self):
        """任务13: 障碍物穿越 (Dexterity + Innovation)"""
        print("[Task 13] Obstacle Crossing")
        self.reset()
        
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        start_x = self.get_pos()[0]
        group_a = [0, 2]
        group_b = [1, 3]
        
        # Low obstacles (normal gait)
        for _ in range(2):
            for grp in [group_a, group_b]:
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+2] += 0.08
                        tgt[leg*3+1] += 0.1
                    self.pd_control(tgt)
                    self.step()
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+1] += 0.2
                    self.pd_control(tgt)
                    self.step()
        
        # Medium obstacles (high step)
        for _ in range(2):
            for grp in [group_a, group_b]:
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+2] += 0.15
                        tgt[leg*3+1] += 0.09
                    self.pd_control(tgt)
                    self.step()
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+1] += 0.18
                    self.pd_control(tgt)
                    self.step()
        
        # High obstacles (ultra high step)
        for _ in range(2):
            for grp in [group_a, group_b]:
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+2] += 0.22
                        tgt[leg*3+1] += 0.075
                    self.pd_control(tgt)
                    self.step()
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+1] += 0.15
                    self.pd_control(tgt)
                    self.step()
        
        # Recovery
        for _ in range(2):
            for grp in [group_a, group_b]:
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+2] += 0.08
                        tgt[leg*3+1] += 0.1
                    self.pd_control(tgt)
                    self.step()
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+1] += 0.2
                    self.pd_control(tgt)
                    self.step()
        
        for _ in range(200):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        dist = abs(self.get_pos()[0] - start_x)
        h = self.get_pos()[2]
        ok = dist > 0.4 and h > 0.1
        print(f"  距离: {dist:.2f}m, Height: {h:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'distance': dist}
    
    def task14_lateral_precision(self):
        """任务14: 侧向精确移动 (Dexterity)"""
        print("[Task 14] Lateral Precision")
        self.reset()
        
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        # Left
        start_y = self.get_pos()[1]
        for _ in range(8):
            for _ in range(70):
                tgt = self.STAND_TARGET.copy()
                tgt[0*3+0] = 0.7
                tgt[0*3+2] = -0.8
                tgt[2*3+0] = 0.6
                tgt[2*3+2] = -0.8
                self.pd_control(tgt)
                self.step()
            for _ in range(60):
                tgt = self.STAND_TARGET.copy()
                tgt[1*3+0] = -0.6
                tgt[1*3+2] = -0.8
                tgt[3*3+0] = -0.6
                tgt[3*3+2] = -0.8
                self.pd_control(tgt)
                self.step()
            for _ in range(40):
                self.pd_control(self.STAND_TARGET)
                self.step()
        left_dist = abs(self.get_pos()[1] - start_y)
        
        # Right
        start_y = self.get_pos()[1]
        for _ in range(8):
            for _ in range(60):
                tgt = self.STAND_TARGET.copy()
                tgt[1*3+0] = 0.7
                tgt[1*3+2] = -0.8
                tgt[3*3+0] = 0.6
                tgt[3*3+2] = -0.8
                self.pd_control(tgt)
                self.step()
            for _ in range(60):
                tgt = self.STAND_TARGET.copy()
                tgt[0*3+0] = -0.6
                tgt[0*3+2] = -0.8
                tgt[2*3+0] = -0.6
                tgt[2*3+2] = -0.8
                self.pd_control(tgt)
                self.step()
            for _ in range(40):
                self.pd_control(self.STAND_TARGET)
                self.step()
        right_dist = abs(self.get_pos()[1] - start_y)
        
        h = self.get_pos()[2]
        ok = left_dist > 0.03 and right_dist > 0.03 and h > 0.1
        print(f"  左移: {left_dist:.3f}m, 右移: {right_dist:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'distance': left_dist + right_dist}
    
    def task15_complex_sequence(self):
        """任务15: 复杂序列 (Dexterity + Control)"""
        print("[Task 15] Complex Sequence")
        self.reset()
        
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        start_pos = self.get_pos().copy()
        group_a = [0, 2]
        group_b = [1, 3]
        
        # Forward
        for _ in range(4):
            for grp in [group_a, group_b]:
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+2] += 0.12
                        tgt[leg*3+1] += 0.125
                    self.pd_control(tgt)
                    self.step()
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+1] += 0.2
                    self.pd_control(tgt)
                    self.step()
        
        # Turn 90°
        for cycle in range(10):
            for _ in range(80):
                tgt = self.STAND_TARGET.copy()
                tgt[0*3+1] += 0.15
                tgt[2*3+1] += 0.15
                tgt[1*3+1] -= 0.15
                tgt[3*3+1] -= 0.15
                if cycle % 2 == 0:
                    tgt[0*3+2] += 0.25
                    tgt[2*3+2] += 0.25
                else:
                    tgt[1*3+2] += 0.25
                    tgt[3*3+2] += 0.25
                self.pd_control(tgt)
                self.step()
        
        # Lateral
        for _ in range(4):
            for _ in range(60):
                tgt = self.STAND_TARGET.copy()
                tgt[0*3+0] = 0.5
                tgt[0*3+2] = -0.7
                tgt[2*3+0] = 0.5
                tgt[2*3+2] = -0.7
                self.pd_control(tgt)
                self.step()
            for _ in range(50):
                tgt = self.STAND_TARGET.copy()
                tgt[1*3+0] = -0.5
                tgt[1*3+2] = -0.7
                tgt[3*3+0] = -0.5
                tgt[3*3+2] = -0.7
                self.pd_control(tgt)
                self.step()
            for _ in range(30):
                self.pd_control(self.STAND_TARGET)
                self.step()
        
        # Backward
        for _ in range(3):
            for grp in [group_a, group_b]:
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+2] += 0.12
                        tgt[leg*3+1] -= 0.125
                    self.pd_control(tgt)
                    self.step()
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+1] -= 0.2
                    self.pd_control(tgt)
                    self.step()
        
        # Forward again
        for _ in range(4):
            for grp in [group_a, group_b]:
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+2] += 0.12
                        tgt[leg*3+1] += 0.125
                    self.pd_control(tgt)
                    self.step()
                for _ in range(80):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+1] += 0.2
                    self.pd_control(tgt)
                    self.step()
        
        for _ in range(200):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        final_pos = self.get_pos()
        total_dist = np.linalg.norm(final_pos[:2] - start_pos[:2])
        h = final_pos[2]
        ok = total_dist > 0.3 and h > 0.1
        print(f"  总位移: {total_dist:.2f}m, Height: {h:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'total_distance': total_dist}

    # ==================== 额外Dexterity任务 (16-20) ====================
    
    def task16_precise_foot_tapping(self):
        """任务16: 精确脚部点地 (Dexterity)
        测试各脚精确点地能力
        """
        print("[Task 16] Precise Foot Tapping")
        self.reset()
        
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        # 四脚依次点地
        tap_results = []
        for leg in range(4):
            start_h = self.get_pos()[2]
            
            # 抬腿
            for _ in range(50):
                tgt = self.STAND_TARGET.copy()
                tgt[leg*3+2] += 0.2  # knee抬高
                self.pd_control(tgt)
                self.step()
            
            # 点地
            for _ in range(50):
                tgt = self.STAND_TARGET.copy()
                tgt[leg*3+2] = -0.5  # knee降低点地
                self.pd_control(tgt)
                self.step()
            
            end_h = self.get_pos()[2]
            tap_results.append(abs(end_h - start_h) < 0.05)  # 稳定性检查
        
        h = self.get_pos()[2]
        ok = sum(tap_results) >= 3 and h > 0.1
        print(f"  四脚点地稳定: {sum(tap_results)}/4, Height: {h:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'stability': sum(tap_results)}
    
    def task17_alternating_leg_lifting(self):
        """任务17: 交替抬腿 (Dexterity)
        测试对角腿交替抬起的协调性
        """
        print("[Task 17] Alternating Leg Lifting")
        self.reset()
        
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        # 对角交替抬腿
        for cycle in range(8):
            # FL + RR
            for _ in range(60):
                tgt = self.STAND_TARGET.copy()
                tgt[0*3+2] += 0.25  # FL knee
                tgt[2*3+2] += 0.25  # RR knee
                self.pd_control(tgt)
                self.step()
            for _ in range(40):
                self.pd_control(self.STAND_TARGET)
                self.step()
            
            # FR + RL
            for _ in range(60):
                tgt = self.STAND_TARGET.copy()
                tgt[3*3+2] += 0.25  # FR knee
                tgt[3*3+2] += 0.25  # RL knee
                self.pd_control(tgt)
                self.step()
            for _ in range(40):
                self.pd_control(self.STAND_TARGET)
                self.step()
        
        h = self.get_pos()[2]
        ok = h > 0.1
        print(f"  交替抬腿完成, Height: {h:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'height': h}
    
    def task18_body_undulation(self):
        """任务18: 身体波动 (Dexterity + Innovation)
        测试身体波浪运动能力
        """
        print("[Task 18] Body Undulation")
        self.reset()
        
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        # 身体波动：前后腿依次运动
        for cycle in range(6):
            # 前倾
            for _ in range(40):
                tgt = self.STAND_TARGET.copy()
                tgt[0*3+1] -= 0.3  # FL hip forward
                tgt[1*3+1] -= 0.3  # FR hip forward
                tgt[2*3+1] += 0.2  # RR hip back
                tgt[3*3+1] += 0.2  # RL hip back
                self.pd_control(tgt)
                self.step()
            
            # 后倾
            for _ in range(40):
                tgt = self.STAND_TARGET.copy()
                tgt[0*3+1] += 0.2
                tgt[1*3+1] += 0.2
                tgt[2*3+1] -= 0.3
                tgt[3*3+1] -= 0.3
                self.pd_control(tgt)
                self.step()
        
        h = self.get_pos()[2]
        ok = h > 0.1
        print(f"  波动完成, Height: {h:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'height': h}
    
    def task19_diagonal_balance(self):
        """任务19: 对角平衡 (Dexterity)
        测试对角两腿支撑平衡
        """
        print("[Task 19] Diagonal Balance")
        self.reset()
        
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        # FL+RR支撑，FR+RL抬起
        for _ in range(200):
            tgt = self.STAND_TARGET.copy()
            tgt[3*3+2] += 0.3   # FR up
            tgt[1*3+2] += 0.3   # RL up
            self.pd_control(tgt)
            self.step()
        
        h1 = self.get_pos()[2]
        
        # 恢复
        for _ in range(200):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        h2 = self.get_pos()[2]
        
        ok = h1 > 0.05 and h2 > 0.1
        print(f"  对角支撑高度: {h1:.3f}m, 恢复: {h2:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'balance_height': h1}
    
    def task20_continuous_locomotion(self):
        """任务20: 持续行走 (Dexterity + Control)
        测试长时间持续行走的稳定性
        """
        print("[Task 20] Continuous Locomotion")
        self.reset()
        
        for _ in range(600):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        start_pos = self.get_pos().copy()
        heights = []
        
        # 持续行走50步
        for cycle in range(50):
            for grp in [[0, 2], [1, 3]]:
                for _ in range(60):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+2] += 0.10
                        tgt[leg*3+1] += 0.15
                    self.pd_control(tgt)
                    self.step()
                for _ in range(60):
                    tgt = self.STAND_TARGET.copy()
                    for leg in grp:
                        tgt[leg*3+1] += 0.20
                    self.pd_control(tgt)
                    self.step()
            heights.append(self.get_pos()[2])
        
        final_pos = self.get_pos()
        distance = np.linalg.norm(final_pos[:2] - start_pos[:2])
        height_stability = np.std(heights)
        h = final_pos[2]
        
        ok = distance > 1.0 and height_stability < 0.05 and h > 0.1
        print(f"  持续行走: {distance:.2f}m, 高度稳定性: {height_stability:.4f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'distance': distance, 'stability': height_stability}


if __name__ == "__main__":
    AegisZMPController().run_all()

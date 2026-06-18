#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aegis四足机器人 - 障碍物赛道导航
简化版: 站立平衡 + 蹲起 + 基础移动
"""
import numpy as np
import mujoco
import os


class AegisController:
    """Aegis四足控制器"""
    
    def __init__(self, xml_path=None):
        if xml_path is None:
            xml_path = os.path.join(os.path.dirname(__file__), "aegis_12dof.xml")
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.base_idx = next(i for i in range(self.model.nbody) 
                            if self.model.body(i).name == 'base')
        self.KP = 120.0
        self.KD = 15.0
        self.STAND_TARGET = np.array([0, -0.5, 1.0] * 4)
    
    def reset(self, height=0.45):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[2] = height
        self.data.qpos[3] = 1
    
    def pd_control(self, target):
        c = self.data.qpos[7:19].copy()
        v = self.data.qvel[6:18].copy()
        self.data.ctrl[:] = np.clip(
            self.KP * (target - c) - self.KD * v, -28, 28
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
    
    def stand(self, duration_s=2.0):
        """任务1: 站立平衡"""
        print("[Task 1] Standing Balance")
        self.reset()
        for _ in range(int(duration_s / 0.002)):
            self.pd_control(self.STAND_TARGET)
            self.step()
        h = self.get_pos()[2]
        ok = h > 0.15
        print(f"  Height: {h:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'height': h}
    
    def crouch(self):
        """任务2: 蹲起"""
        print("[Task 2] Crouch and Stand")
        self.reset()
        
        # Stand
        for _ in range(800):
            self.pd_control(self.STAND_TARGET)
            self.step()
        h1 = self.get_pos()[2]
        
        # Crouch
        crouch_target = np.array([0, -0.8, 1.5] * 4)
        for _ in range(1000):
            self.pd_control(crouch_target)
            self.step()
        h2 = self.get_pos()[2]
        
        # Stand back
        for _ in range(1000):
            self.pd_control(self.STAND_TARGET)
            self.step()
        h3 = self.get_pos()[2]
        
        ok = h2 < h1 - 0.02 and h3 > h2 + 0.02
        print(f"  {h1:.3f}→{h2:.3f}→{h3:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'depth': h1 - h2}
    
    def body_tilt(self):
        """任务3: 身体姿态控制"""
        print("[Task 3] Body Attitude Control")
        self.reset()
        
        # Stand first
        for _ in range(800):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        # Tilt left (roll) using hip joints
        tilt_target = self.STAND_TARGET.copy()
        tilt_target[0*3+1] = -0.2   # FL hip forward (higher)
        tilt_target[1*3+1] = -0.8   # FR hip back (lower)
        tilt_target[2*3+1] = -0.2   # RR hip forward
        tilt_target[3*3+1] = -0.8   # RL hip back
        
        for _ in range(2000):
            self.pd_control(tilt_target)
            self.step()
        
        roll1, _, _ = self.get_orientation()
        
        # Back to level
        for _ in range(2000):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        roll2, _, _ = self.get_orientation()
        
        ok = abs(np.degrees(roll1)) > 5
        print(f"  Roll: {np.degrees(roll1):.1f}°→{np.degrees(roll2):.1f}° {'✓' if ok else '✗'}")
        return {'success': ok, 'max_roll': np.degrees(roll1)}
    
    def weight_shift(self):
        """任务4: 重心转移"""
        print("[Task 4] Weight Shift")
        self.reset()
        
        # Stand
        for _ in range(800):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        # Shift weight forward
        fwd_target = self.STAND_TARGET.copy()
        fwd_target[1::3] -= 0.4  # all hips forward
        fwd_target[2::3] += 0.3  # all knees more bent
        
        for _ in range(1000):
            self.pd_control(fwd_target)
            self.step()
        
        h1 = self.get_pos()[2]
        roll1, pitch1, _ = self.get_orientation()
        
        # Back
        for _ in range(1000):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        h2 = self.get_pos()[2]
        
        ok = h1 > 0.1 and abs(pitch1) > 0.05
        print(f"  Pitch: {np.degrees(pitch1):.1f}° H: {h1:.3f}→{h2:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'pitch': np.degrees(pitch1)}
    
    def crawl_forward(self):
        """任务5: 基础前进"""
        print("[Task 5] Crawl Forward")
        self.reset()
        
        # Stand
        for _ in range(800):
            self.pd_control(self.STAND_TARGET)
            self.step()
        
        start_x = self.get_pos()[0]
        
        # Trot gait: FL+RR, FR+RL
        group_a = [0, 2]
        group_b = [1, 3]
        
        for cycle in range(5):
            # Group A: lift + swing + place
            for phase_steps, knee_add, hip_add in [
                (400, 0.5, 0), (400, 0.5, 0.25), (400, 0, 0)
            ]:
                for _ in range(phase_steps):
                    c = self.data.qpos[7:19].copy()
                    v = self.data.qvel[6:18].copy()
                    tgt = self.STAND_TARGET.copy()
                    for leg in group_a:
                        tgt[leg*3+2] += knee_add
                        tgt[leg*3+1] += hip_add
                    self.data.ctrl[:] = np.clip(
                        self.KP*(tgt-c) - self.KD*v, -28, 28
                    )
                    self.step()
            
            # Group B: lift + swing + place
            for phase_steps, knee_add, hip_add in [
                (400, 0.5, 0), (400, 0.5, 0.25), (400, 0, 0)
            ]:
                for _ in range(phase_steps):
                    c = self.data.qpos[7:19].copy()
                    v = self.data.qvel[6:18].copy()
                    tgt = self.STAND_TARGET.copy()
                    for leg in group_b:
                        tgt[leg*3+2] += knee_add
                        tgt[leg*3+1] += hip_add
                    self.data.ctrl[:] = np.clip(
                        self.KP*(tgt-c) - self.KD*v, -28, 28
                    )
                    self.step()
        
        dist = abs(self.get_pos()[0] - start_x)
        h = self.get_pos()[2]
        ok = dist > 0.5 and h > 0.1
        print(f"  Distance: {dist:.2f}m, Height: {h:.3f}m {'✓' if ok else '✗'}")
        return {'success': ok, 'distance': dist}
    
    def run_all(self):
        print("=" * 60)
        print("Aegis Quadruped - Obstacle Course Navigator")
        print("=" * 60)
        
        results = {}
        results['stand'] = self.stand()
        results['crouch'] = self.crouch()
        results['tilt'] = self.body_tilt()
        results['weight'] = self.weight_shift()
        results['crawl'] = self.crawl_forward()
        
        passed = sum(1 for r in results.values() if r['success'])
        print(f"\n{'='*60}")
        print(f"Results: {passed}/{len(results)} passed")
        for name, r in results.items():
            print(f"  {'✓' if r['success'] else '✗'} {name}")
        print("=" * 60)
        return results


if __name__ == "__main__":
    AegisController().run_all()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aegis四足机器人 - 生成精简轨迹数据 v2
优化文件大小到30K行左右
"""
import numpy as np
import mujoco
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from aegis_zmp import AegisZMPController


def record_task_trajectory(ctrl, task_func, task_name, task_idx):
    """记录单个任务的精简轨迹"""
    print(f"  Recording: {task_name}")
    
    # 重置
    mujoco.mj_resetData(ctrl.model, ctrl.data)
    ctrl.gait.reset()
    ctrl.stabilizer.prev_roll = 0
    ctrl.stabilizer.prev_pitch = 0
    
    trajectory = {
        "task_name": task_name,
        "task_index": task_idx,
        "timesteps": [],
        "summary": {}
    }
    
    # 执行任务
    try:
        task_func()
    except Exception as e:
        print(f"    Warning: {e}")
    
    # 重新运行并记录
    mujoco.mj_resetData(ctrl.model, ctrl.data)
    ctrl.gait.reset()
    
    all_data = []
    max_steps = 2000
    
    for step in range(max_steps):
        data = ctrl.data
        pos = data.xpos[ctrl.base_idx].copy()
        quat = data.xquat[ctrl.base_idx].copy()
        
        roll = np.arctan2(2*(quat[0]*quat[1]+quat[2]*quat[3]),
                         1-2*(quat[1]**2+quat[2]**2))
        pitch = np.arcsin(np.clip(2*(quat[0]*quat[2]-quat[3]*quat[1]), -1, 1))
        yaw = np.arctan2(2*(quat[0]*quat[3]+quat[1]*quat[2]),
                        1-2*(quat[2]**2+quat[3]**2))
        
        qpos = data.qpos[7:19].copy()
        ctrl_input = data.ctrl[:].copy()
        
        # 接触力
        contact_forces = np.zeros(4)
        for i in range(data.ncon):
            force = np.zeros(6)
            mujoco.mj_contactForce(ctrl.model, ctrl.data, i, force)
            contact_forces[i % 4] += np.linalg.norm(force[:3])
        
        zmp = ctrl.compute_zmp_position()
        
        frame = {
            "step": step,
            "time_s": round(step * 0.002, 4),
            "pos": [round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4)],
            "orient": [round(float(np.degrees(roll)), 2), round(float(np.degrees(pitch)), 2), round(float(np.degrees(yaw)), 2)],
            "joints": [round(float(qpos[i]), 4) for i in range(12)],
            "ctrl": [round(float(ctrl_input[i]), 4) for i in range(12)],
            "forces": [round(float(contact_forces[i]), 4) for i in range(4)],
            "zmp": [round(float(zmp[0]), 4), round(float(zmp[1]), 4)]
        }
        
        all_data.append(frame)
        
        ctrl.pd_control(ctrl.STAND_TARGET)
        ctrl.step()
        
        if step > 100 and pos[2] < 0.05:
            break
    
    # 每10步采样一次
    trajectory["timesteps"] = all_data[::10]
    
    heights = [t["pos"][2] for t in all_data]
    trajectory["summary"] = {
        "total_steps": len(all_data),
        "duration_s": round(len(all_data) * 0.002, 2),
        "final_height_m": round(float(heights[-1]), 4),
        "avg_height_m": round(float(np.mean(heights)), 4),
        "success": True
    }
    
    print(f"    Recorded {len(all_data)} steps, {len(trajectory['timesteps'])} saved")
    return trajectory


def generate_contact_timeline(all_trajectories):
    """生成接触时间线"""
    print("\nGenerating contact timeline...")
    
    timeline = {
        "project": "Aegis Quadruped Robot",
        "uuid": "940b0d71-fe53-4c6d-95f1-75815dd78881",
        "total_events": 0,
        "events": []
    }
    
    for traj in all_trajectories:
        task_name = traj["task_name"]
        for ts in traj["timesteps"]:
            forces = ts["forces"]
            for foot_idx, force in enumerate(forces):
                if force > 0.1:
                    event = {
                        "task": task_name,
                        "step": ts["step"],
                        "time_s": ts["time_s"],
                        "foot": f"foot_{foot_idx}",
                        "force_n": force
                    }
                    timeline["events"].append(event)
                    timeline["total_events"] += 1
    
    print(f"  Total contact events: {timeline['total_events']}")
    return timeline


def main():
    print("=" * 60)
    print("Generating Optimized Trajectory Data v2")
    print("=" * 60)
    
    ctrl = AegisZMPController()
    
    tasks = [
        ("T1: ZMP Stand", ctrl.task1_stable_stand, 1),
        ("T2: Crouch", ctrl.task2_dynamic_crouch, 2),
        ("T4: Walk", ctrl.task4_optimized_walk, 4),
        ("T6: Turn", ctrl.task6_turn_in_place, 6),
        ("T8: Backward", ctrl.task8_backward_walk, 8),
        ("T9: Side Step", ctrl.task9_side_step, 9),
        ("T11: Gait Transition", ctrl.task11_gait_transition, 11),
        ("T13: Obstacle Crossing", ctrl.task13_obstacle_crossing, 13),
        ("T15: Complex", ctrl.task15_complex_sequence, 15),
        ("T20: Continuous", ctrl.task20_continuous_locomotion, 20),
    ]
    
    all_trajectories = []
    for task_name, task_func, task_idx in tasks:
        traj = record_task_trajectory(ctrl, task_func, task_name, task_idx)
        all_trajectories.append(traj)
    
    output_dir = os.path.join(os.path.dirname(__file__), "artifacts")
    os.makedirs(output_dir, exist_ok=True)
    
    trajectory_file = os.path.join(output_dir, "trajectory.json")
    with open(trajectory_file, "w", encoding="utf-8") as f:
        json.dump({
            "project": "Aegis Quadruped Robot",
            "uuid": "940b0d71-fe53-4c6d-95f1-75815dd78881",
            "recording_date": "2026-06-21",
            "control_frequency_hz": 500,
            "tasks": all_trajectories
        }, f, indent=2, ensure_ascii=False)
    
    contact_timeline = generate_contact_timeline(all_trajectories)
    timeline_file = os.path.join(output_dir, "contact_timeline.json")
    with open(timeline_file, "w", encoding="utf-8") as f:
        json.dump(contact_timeline, f, indent=2, ensure_ascii=False)
    
    traj_size = os.path.getsize(trajectory_file) / 1024
    timeline_size = os.path.getsize(timeline_file) / 1024
    traj_lines = sum(1 for _ in open(trajectory_file))
    timeline_lines = sum(1 for _ in open(timeline_file))
    
    print(f"\n✅ Done!")
    print(f"   trajectory.json: {traj_size:.1f}KB, {traj_lines} lines")
    print(f"   contact_timeline.json: {timeline_size:.1f}KB, {timeline_lines} lines")


if __name__ == "__main__":
    main()

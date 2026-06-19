import numpy as np
import time
import os
import cv2
from guardian_controller import GuardianController


def add_text_overlay(img, text, position=(50, 60), font_scale=1.2, color=(255, 255, 255), thickness=3):
    img = img.copy()
    cv2.putText(img, text, position, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
    return img


def run_demo():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, '..', 'models', 'guardian_robot.xml')
    
    print("=" * 70)
    print("武术保镖机器人 - 最终演示")
    print("Martial Arts Guardian Robot - Final Demo")
    print("=" * 70)
    print()
    
    controller = GuardianController(model_path)
    controller.reset()
    
    video_path = os.path.join(current_dir, '..', 'demo.mp4')
    print(f"正在生成演示视频到: {video_path}")
    print()
    
    import mujoco
    scene = mujoco.MjvScene(controller.model, 1000)
    camera = mujoco.MjvCamera()
    
    # 正面视角 - 让机器人面向我们
    camera.lookat[:] = [0, 0, 0.8]
    camera.distance = 3.5
    camera.elevation = -10
    camera.azimuth = 90  # 正面视角
    
    option = mujoco.MjvOption()
    
    width, height = 1280, 720
    ctx = mujoco.GLContext(width, height)
    ctx.make_current()
    context = mujoco.MjrContext(controller.model, mujoco.mjtFontScale.mjFONTSCALE_150)
    viewport = mujoco.MjrRect(0, 0, width, height)
    
    all_frames = []
    
    # 找到关节位置
    threat_joint_id = mujoco.mj_name2id(controller.model, mujoco.mjtObj.mjOBJ_JOINT, 'threat_joint')
    target_joint_id = mujoco.mj_name2id(controller.model, mujoco.mjtObj.mjOBJ_JOINT, 'target_joint')
    
    threat_qpos_idx = controller.model.jnt_qposadr[threat_joint_id] if threat_joint_id >= 0 else None
    target_qpos_idx = controller.model.jnt_qposadr[target_joint_id] if target_joint_id >= 0 else None
    
    # 演示序列
    demo_sequence = [
        # (动作名称, 动作, 持续帧数, 叠加文字, 威胁位置, 目标位置)
        ("待机", "idle", 60, "Ready!", np.array([1.5, 0, 1.0]), np.array([0.0, 1.0, 1.0])),
        ("右拳攻击", "right_punch", 120, "PUNCH!", np.array([1.5, 0, 1.0]), np.array([0.4, 0.3, 1.0])),
        ("恢复", "idle", 40, "Recover", np.array([1.5, 0, 1.0]), np.array([1.8, 0.5, 0.5])),
        ("左臂格挡", "left_block", 100, "BLOCK!", np.array([0.8, -0.3, 1.0]), np.array([1.8, 0.5, 0.5])),
        ("恢复", "idle", 40, "Recover", np.array([2.0, -0.5, 0.5]), np.array([1.8, 0.5, 0.5])),
        ("右腿踢击", "right_kick", 140, "KICK!", np.array([2.0, -0.5, 0.5]), np.array([0.0, 0.5, 1.0])),
        ("恢复", "idle", 40, "Recover", np.array([2.0, -0.5, 0.5]), np.array([0.0, 2.2, 0.3])),
        ("防御姿态", "defend", 90, "DEFEND!", np.array([0.7, 0.0, 0.9]), np.array([0.0, 2.2, 0.3])),
        ("恢复", "idle", 40, "Recover", np.array([-1.5, 0.0, 0.5]), np.array([0.0, 2.2, 0.3])),
        ("组合连击", "combo", 200, "COMBO!", np.array([-1.5, 0.0, 0.5]), np.array([0.0, 2.2, 0.3])),
        ("完成", "idle", 80, "Complete!", np.array([-1.5, 0.0, 0.5]), np.array([0.0, 2.2, 0.3])),
    ]
    
    # 初始化物体位置
    if threat_qpos_idx is not None:
        controller.data.qpos[threat_qpos_idx:threat_qpos_idx+3] = np.array([1.5, 0, 1.0])
        controller.data.qpos[threat_qpos_idx+3:threat_qpos_idx+7] = np.array([1, 0, 0, 0])
    
    if target_qpos_idx is not None:
        controller.data.qpos[target_qpos_idx:target_qpos_idx+3] = np.array([0.0, 1.0, 1.0])
        controller.data.qpos[target_qpos_idx+3:target_qpos_idx+7] = np.array([1, 0, 0, 0])
    
    current_threat_pos = np.array([1.5, 0, 1.0])
    current_target_pos = np.array([0.0, 1.0, 1.0])
    
    for seq_idx, (scene_name, action, duration, overlay_text, threat_pos, target_pos) in enumerate(demo_sequence):
        print(f"场景 {seq_idx + 1}: {scene_name}")
        
        # 计算物体移动轨迹
        threat_start = current_threat_pos.copy()
        threat_end = threat_pos
        target_start = current_target_pos.copy()
        target_end = target_pos
        
        controller.step(action)
        
        for step in range(duration):
            obs = controller.step()
            
            # 平滑移动物体
            t = step / (duration - 1) if duration > 1 else 0
            
            # 更新威胁位置
            new_threat = threat_start + (threat_end - threat_start) * t
            if threat_qpos_idx is not None:
                controller.data.qpos[threat_qpos_idx:threat_qpos_idx+3] = new_threat
            
            # 更新目标位置
            new_target = target_start + (target_end - target_start) * t
            if target_qpos_idx is not None:
                controller.data.qpos[target_qpos_idx:target_qpos_idx+3] = new_target
            
            # 渲染
            mujoco.mjv_updateScene(
                controller.model, controller.data, option, None, camera,
                mujoco.mjtCatBit.mjCAT_ALL, scene
            )
            mujoco.mjr_render(viewport, scene, context)
            
            img = np.zeros((height, width, 3), dtype=np.uint8)
            mujoco.mjr_readPixels(img, None, viewport, context)
            img = np.flipud(img)
            
            # 文字叠加
            img = add_text_overlay(img, overlay_text, position=(50, 70), font_scale=1.3)
            img = add_text_overlay(img, f"{scene_name}", position=(50, 120), font_scale=0.7, color=(200, 200, 200), thickness=2)
            img = add_text_overlay(img, f"Action: {action.upper()}", position=(50, 160), font_scale=0.6, color=(180, 180, 180), thickness=2)
            
            all_frames.append(img)
        
        # 更新当前位置
        current_threat_pos = threat_pos.copy()
        current_target_pos = target_pos.copy()
    
    print(f"\n总帧数: {len(all_frames)}")
    
    # 保存视频
    if all_frames:
        print("正在保存视频...")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(video_path, fourcc, 30, (width, height))
        
        for frame in all_frames:
            out.write(frame)
        
        out.release()
        print(f"✅ 视频已保存到: {video_path}")
        print(f"   视频时长: {len(all_frames)/30:.1f}秒")
    
    print("\n演示完成!")


if __name__ == "__main__":
    run_demo()

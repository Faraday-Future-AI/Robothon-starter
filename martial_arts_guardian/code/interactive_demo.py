import numpy as np
import time
import os
import cv2
from guardian_controller import GuardianController


def add_text_overlay(img, text, position=(50, 60), font_scale=1.2, color=(255, 255, 255), thickness=3):
    img = img.copy()
    cv2.putText(img, text, position, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
    return img


def move_object_smoothly(controller, obj_name, start_pos, end_pos, steps):
    """平滑移动物体"""
    positions = []
    for i in range(steps):
        t = i / (steps - 1)
        pos = start_pos + (end_pos - start_pos) * t
        positions.append(pos)
    
    # 在MuJoCo中设置物体位置
    body_id = mujoco.mj_name2id(controller.model, mujoco.mjtObj.mjOBJ_BODY, obj_name)
    if body_id >= 0:
        # 找到物体的关节索引
        joint_id = mujoco.mj_name2id(controller.model, mujoco.mjtObj.mjOBJ_JOINT, obj_name + '_joint')
        if joint_id >= 0:
            qpos_idx = controller.model.jnt_qposadr[joint_id]
            return positions, qpos_idx
    return positions, None


def run_interactive_demo():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, '..', 'models', 'guardian_robot.xml')
    
    print("=" * 70)
    print("武术保镖机器人 - 互动演示")
    print("Martial Arts Guardian Robot - Interactive Demo")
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
    
    # 正面视角 - 从正面看机器人
    camera.lookat[:] = [0, 0, 0.8]  # 看向机器人中心
    camera.distance = 3.5  # 距离适中
    camera.elevation = -10  # 略微俯视
    camera.azimuth = 90  # 正面视角
    
    option = mujoco.MjvOption()
    
    width, height = 1280, 720
    ctx = mujoco.GLContext(width, height)
    ctx.make_current()
    context = mujoco.MjrContext(controller.model, mujoco.mjtFontScale.mjFONTSCALE_150)
    viewport = mujoco.MjrRect(0, 0, width, height)
    
    all_frames = []
    
    # 找到威胁和目标物体的关节位置
    threat_joint_id = mujoco.mj_name2id(controller.model, mujoco.mjtObj.mjOBJ_JOINT, 'threat_joint')
    target_joint_id = mujoco.mj_name2id(controller.model, mujoco.mjtObj.mjOBJ_JOINT, 'target_joint')
    
    threat_qpos_idx = controller.model.jnt_qposadr[threat_joint_id] if threat_joint_id >= 0 else None
    target_qpos_idx = controller.model.jnt_qposadr[target_joint_id] if target_joint_id >= 0 else None
    
    # 定义演示场景
    demo_scenes = [
        # 场景1: 待机状态
        {
            'name': '待机状态',
            'action': 'idle',
            'duration': 60,
            'overlay': 'Ready!',
            'target_pos': None,
            'threat_pos': None
        },
        # 场景2: 右拳攻击 - 打向目标物体
        {
            'name': '右拳攻击',
            'action': 'right_punch',
            'duration': 120,
            'overlay': 'Punch!',
            'target_pos': np.array([0.6, 0.3, 1.1]),
            'threat_pos': None
        },
        # 场景3: 待机恢复
        {
            'name': '待机恢复',
            'action': 'idle',
            'duration': 40,
            'overlay': 'Recover',
            'target_pos': np.array([2.0, 0.5, 0.5]),  # 目标被打飞
            'threat_pos': None
        },
        # 场景4: 左臂格挡 - 防御接近的威胁
        {
            'name': '左臂格挡',
            'action': 'left_block',
            'duration': 100,
            'overlay': 'Block!',
            'target_pos': np.array([2.0, 0.5, 0.5]),
            'threat_pos': np.array([0.8, -0.3, 1.0])  # 威胁靠近
        },
        # 场景5: 待机恢复
        {
            'name': '待机恢复',
            'action': 'idle',
            'duration': 40,
            'overlay': 'Recover',
            'target_pos': np.array([2.0, 0.5, 0.5]),
            'threat_pos': np.array([2.0, -0.5, 0.5])  # 威胁被挡开
        },
        # 场景6: 右腿踢击 - 踢向目标
        {
            'name': '右腿踢击',
            'action': 'right_kick',
            'duration': 140,
            'overlay': 'Kick!',
            'target_pos': np.array([0.0, 0.6, 1.0]),  # 目标回到前面
            'threat_pos': np.array([2.0, -0.5, 0.5])
        },
        # 场景7: 待机恢复
        {
            'name': '待机恢复',
            'action': 'idle',
            'duration': 40,
            'overlay': 'Recover',
            'target_pos': np.array([0.0, 2.5, 0.3]),  # 目标被踢飞
            'threat_pos': np.array([2.0, -0.5, 0.5])
        },
        # 场景8: 防御姿态 - 威胁快速接近
        {
            'name': '防御姿态',
            'action': 'defend',
            'duration': 90,
            'overlay': 'Defend!',
            'target_pos': np.array([0.0, 2.5, 0.3]),
            'threat_pos': np.array([0.7, 0.0, 0.9])  # 威胁靠近
        },
        # 场景9: 待机恢复
        {
            'name': '待机恢复',
            'action': 'idle',
            'duration': 40,
            'overlay': 'Recover',
            'target_pos': np.array([0.0, 2.5, 0.3]),
            'threat_pos': np.array([-1.5, 0.0, 0.5])  # 威胁退走
        },
        # 场景10: 组合连击
        {
            'name': '组合连击',
            'action': 'combo',
            'duration': 200,
            'overlay': 'Combo!',
            'target_pos': np.array([0.0, 2.5, 0.3]),
            'threat_pos': np.array([-1.5, 0.0, 0.5])
        },
        # 场景11: 结束待机
        {
            'name': '结束待机',
            'action': 'idle',
            'duration': 80,
            'overlay': 'Complete!',
            'target_pos': np.array([0.0, 2.5, 0.3]),
            'threat_pos': np.array([-1.5, 0.0, 0.5])
        }
    ]
    
    # 记录初始位置
    initial_threat_pos = np.array([1.5, 0, 1.0])
    initial_target_pos = np.array([0.0, 1.0, 1.0])
    
    current_threat_pos = initial_threat_pos.copy()
    current_target_pos = initial_target_pos.copy()
    
    for scene_idx, scene in enumerate(demo_scenes):
        print(f"\n场景 {scene_idx + 1}: {scene['name']}")
        
        # 重置状态
        controller.step(scene['action'])
        
        # 计算物体移动轨迹
        threat_trajectory = []
        target_trajectory = []
        
        if scene['threat_pos'] is not None:
            # 平滑移动威胁
            start = current_threat_pos.copy()
            end = scene['threat_pos']
            for i in range(scene['duration']):
                t = i / (scene['duration'] - 1)
                pos = start + (end - start) * t
                threat_trajectory.append(pos)
            current_threat_pos = scene['threat_pos'].copy()
        
        if scene['target_pos'] is not None:
            # 平滑移动目标
            start = current_target_pos.copy()
            end = scene['target_pos']
            for i in range(scene['duration']):
                t = i / (scene['duration'] - 1)
                pos = start + (end - start) * t
                target_trajectory.append(pos)
            current_target_pos = scene['target_pos'].copy()
        
        # 执行场景
        for step in range(scene['duration']):
            obs = controller.step()
            
            # 更新物体位置
            if len(threat_trajectory) > step and threat_qpos_idx is not None:
                controller.data.qpos[threat_qpos_idx:threat_qpos_idx+3] = threat_trajectory[step]
                controller.data.qpos[threat_qpos_idx+3:threat_qpos_idx+7] = np.array([1, 0, 0, 0])
            
            if len(target_trajectory) > step and target_qpos_idx is not None:
                controller.data.qpos[target_qpos_idx:target_qpos_idx+3] = target_trajectory[step]
                controller.data.qpos[target_qpos_idx+3:target_qpos_idx+7] = np.array([1, 0, 0, 0])
            
            # 渲染
            mujoco.mjv_updateScene(
                controller.model, controller.data, option, None, camera,
                mujoco.mjtCatBit.mjCAT_ALL, scene
            )
            mujoco.mjr_render(viewport, scene, context)
            
            img = np.zeros((height, width, 3), dtype=np.uint8)
            mujoco.mjr_readPixels(img, None, viewport, context)
            img = np.flipud(img)
            
            # 添加文字叠加
            img = add_text_overlay(img, scene['overlay'], position=(50, 70), font_scale=1.3)
            
            # 添加场景信息
            scene_info = f"Scene {scene_idx + 1}/{len(demo_scenes)}"
            img = add_text_overlay(img, scene_info, position=(50, 120), font_scale=0.7, color=(200, 200, 200), thickness=2)
            
            # 添加动作信息
            action_info = f"Action: {controller.current_action.upper()}"
            img = add_text_overlay(img, action_info, position=(50, 160), font_scale=0.6, color=(180, 180, 180), thickness=2)
            
            all_frames.append(img)
    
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
    run_interactive_demo()

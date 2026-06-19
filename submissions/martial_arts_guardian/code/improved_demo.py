import numpy as np
import time
import os
import cv2
from guardian_controller import GuardianController


def add_text_overlay(img, text, position=(50, 60), font_scale=1.2, color=(255, 255, 255), thickness=3):
    img = img.copy()
    cv2.putText(img, text, position, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
    return img


def run_improved_demo():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, '..', 'models', 'guardian_robot.xml')
    
    print("=" * 70)
    print("武术保镖机器人 - 改进版演示")
    print("Martial Arts Guardian Robot - Improved Demo")
    print("=" * 70)
    print()
    
    controller = GuardianController(model_path)
    controller.reset()
    
    video_path = os.path.join(current_dir, '..', 'demo.mp4')
    print(f"正在生成演示视频到: {video_path}")
    print()
    
    print("场景设置:")
    print("- 机器人: 具有26个关节的类人型机器人")
    print("- 装备: 加速度计、陀螺仪、测距仪、力传感器")
    print("- 功能: 攻击、防御、连击、威胁检测")
    print()
    
    import mujoco
    scene = mujoco.MjvScene(controller.model, 1000)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0, 0, 0.8]
    camera.distance = 4.0
    camera.elevation = -20
    camera.azimuth = 45
    option = mujoco.MjvOption()
    
    width, height = 1280, 720
    ctx = mujoco.GLContext(width, height)
    ctx.make_current()
    context = mujoco.MjrContext(controller.model, mujoco.mjtFontScale.mjFONTSCALE_150)
    viewport = mujoco.MjrRect(0, 0, width, height)
    
    all_frames = []
    
    demo_scenarios = [
        {
            "name": "场景1: 待机状态",
            "description": "机器人进入待机状态，保持稳定",
            "action": "idle",
            "duration": 120,
            "overlay": "Idle State",
            "move_threat": False
        },
        {
            "name": "场景2: 右拳攻击",
            "description": "机器人执行快速右直拳攻击",
            "action": "right_punch",
            "duration": 150,
            "overlay": "Right Punch Attack!",
            "move_threat": False
        },
        {
            "name": "场景3: 待机恢复",
            "description": "机器人恢复到待机状态",
            "action": "idle",
            "duration": 60,
            "overlay": "Recovering...",
            "move_threat": False
        },
        {
            "name": "场景4: 左臂格挡",
            "description": "机器人抬起左臂进行防御格挡",
            "action": "left_block",
            "duration": 120,
            "overlay": "Left Arm Block!",
            "move_threat": False
        },
        {
            "name": "场景5: 待机恢复",
            "description": "机器人恢复到待机状态",
            "action": "idle",
            "duration": 60,
            "overlay": "Recovering...",
            "move_threat": False
        },
        {
            "name": "场景6: 右腿踢击",
            "description": "机器人使用右腿进行高踢攻击",
            "action": "right_kick",
            "duration": 180,
            "overlay": "Right Leg Kick!",
            "move_threat": False
        },
        {
            "name": "场景7: 待机恢复",
            "description": "机器人恢复到待机状态",
            "action": "idle",
            "duration": 60,
            "overlay": "Recovering...",
            "move_threat": False
        },
        {
            "name": "场景8: 威胁检测与防御",
            "description": "检测到威胁时进入防御姿态",
            "action": "defend",
            "duration": 150,
            "overlay": "⚠️ Threat Detected! Defending!",
            "move_threat": True
        },
        {
            "name": "场景9: 待机恢复",
            "description": "机器人恢复到待机状态",
            "action": "idle",
            "duration": 60,
            "overlay": "Recovering...",
            "move_threat": False
        },
        {
            "name": "场景10: 组合连击",
            "description": "展示完整的武术组合动作（拳-挡-踢）",
            "action": "combo",
            "duration": 200,
            "overlay": "Combo Attack! Punch-Block-Kick!",
            "move_threat": False
        },
        {
            "name": "场景11: 待机结束",
            "description": "演示结束，机器人回到待机状态",
            "action": "idle",
            "duration": 90,
            "overlay": "Demo Complete!",
            "move_threat": False
        }
    ]
    
    total_steps = 0
    start_time = time.time()
    
    for scenario_idx, scenario in enumerate(demo_scenarios):
        print("-" * 70)
        print(scenario["name"])
        print("-" * 70)
        print(scenario["description"])
        print()
        
        controller.step(scenario["action"])
        
        if "move_threat" in scenario and scenario["move_threat"]:
            controller.set_threat_position(np.array([0.9, 0, 0.9]))
        
        for step in range(scenario["duration"]):
            obs = controller.step()
            
            threat_detected = controller.detect_threat()
            if threat_detected and step % 30 == 0:
                dist = np.linalg.norm(controller.threat_position - obs['torso_position'])
                print(f"  [威胁警告] 距离: {dist:.2f}m | 位置: {controller.threat_position}")
            
            if step % 40 == 0:
                print(f"  进度: {step/scenario['duration']*100:.0f}% | 动作: {controller.current_action}")
            
            # 渲染画面
            mujoco.mjv_updateScene(
                controller.model, controller.data, option, None, camera,
                mujoco.mjtCatBit.mjCAT_ALL, scene
            )
            mujoco.mjr_render(viewport, scene, context)
            
            img = np.zeros((height, width, 3), dtype=np.uint8)
            mujoco.mjr_readPixels(img, None, viewport, context)
            img = np.flipud(img)
            
            # 添加文字叠加
            img = add_text_overlay(img, scenario["overlay"], position=(50, 70), font_scale=1.1)
            
            # 添加场景信息
            scene_info = f"Scenario {scenario_idx + 1}/{len(demo_scenarios)}"
            img = add_text_overlay(img, scene_info, position=(50, 120), font_scale=0.7, color=(200, 200, 200), thickness=2)
            
            # 添加动作信息
            action_info = f"Action: {controller.current_action.upper()}"
            img = add_text_overlay(img, action_info, position=(50, 160), font_scale=0.6, color=(180, 180, 180), thickness=2)
            
            # 添加威胁警告
            if threat_detected:
                img = add_text_overlay(img, "⚠️ THREAT NEARBY!", position=(50, 200), font_scale=0.7, color=(0, 0, 255), thickness=2)
            
            all_frames.append(img)
            total_steps += 1
            
            # 稍微慢一点，让动作更清晰
            time.sleep(0.0015)
        
        print()
    
    elapsed_time = time.time() - start_time
    print("=" * 70)
    print("演示完成！")
    print(f"总步数: {total_steps}")
    print(f"运行时间: {elapsed_time:.2f}秒")
    print(f"平均步速: {total_steps/elapsed_time:.1f} steps/sec")
    print("=" * 70)
    print()
    
    print("传感器数据摘要:")
    sensors = controller.get_sensor_data()
    for key, value in list(sensors.items())[:5]:
        if isinstance(value, np.ndarray) and len(value) > 0:
            print(f"  {key}: {value.shape if hasattr(value, 'shape') else len(value)} 维")
    
    print()
    print("项目特性总结:")
    print("[OK] 完整的类人型机器人模型 (26个关节)")
    print("[OK] 多种执行器 (位置控制电机)")
    print("[OK] 丰富的传感器套件")
    print("[OK] 预定义的武术动作轨迹")
    print("[OK] 威胁检测系统")
    print("[OK] 高速连击能力")
    print("[OK] 防御姿态机制")
    print()
    
    if all_frames:
        print("正在保存视频...")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(video_path, fourcc, 30, (width, height))
        
        for frame in all_frames:
            out.write(frame)
        
        out.release()
        print(f"✅ 视频已保存到: {video_path}")
    else:
        print("❌ 没有生成任何帧")


if __name__ == "__main__":
    run_improved_demo()

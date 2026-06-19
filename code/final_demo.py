import numpy as np
import time
import os
import cv2
from guardian_controller import GuardianController


def add_text_overlay(img, text, position=(50, 60), font_scale=1.2, color=(255, 255, 255), thickness=3):
    img = img.copy()
    cv2.putText(img, text, position, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
    return img


def run_final_demo():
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
    
    print("场景设置:")
    print("- 机器人: 具有26个关节的类人型机器人")
    print("- 装备: 传感器系统")
    print("- 功能: 攻击、防御、连击、威胁检测")
    print()
    
    import mujoco
    scene = mujoco.MjvScene(controller.model, 1000)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0, 0, 0.8]
    camera.distance = 4.0
    camera.elevation = -15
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
            "description": "机器人进入待机状态",
            "action": "idle",
            "duration": 80,
            "overlay": "Idle State",
            "threat_pos": np.array([1.5, 0, 1.0])
        },
        {
            "name": "场景2: 右拳攻击",
            "description": "机器人执行快速右直拳攻击",
            "action": "right_punch",
            "duration": 180,
            "overlay": "Right Punch Attack!"
        },
        {
            "name": "场景3: 待机恢复",
            "description": "机器人恢复到待机状态",
            "action": "idle",
            "duration": 60,
            "overlay": "Recovering..."
        },
        {
            "name": "场景4: 左臂格挡",
            "description": "机器人抬起左臂进行防御格挡",
            "action": "left_block",
            "duration": 160,
            "overlay": "Left Arm Block!"
        },
        {
            "name": "场景5: 待机恢复",
            "description": "机器人恢复到待机状态",
            "action": "idle",
            "duration": 60,
            "overlay": "Recovering..."
        },
        {
            "name": "场景6: 右腿踢击",
            "description": "机器人使用右腿进行高踢攻击",
            "action": "right_kick",
            "duration": 200,
            "overlay": "Right Leg Kick!"
        },
        {
            "name": "场景7: 待机恢复",
            "description": "机器人恢复到待机状态",
            "action": "idle",
            "duration": 60,
            "overlay": "Recovering..."
        },
        {
            "name": "场景8: 防御姿态",
            "description": "进入防御姿态",
            "action": "defend",
            "duration": 120,
            "overlay": "Defense Posture!"
        },
        {
            "name": "场景9: 待机恢复",
            "description": "机器人恢复到待机状态",
            "action": "idle",
            "duration": 60,
            "overlay": "Recovering..."
        },
        {
            "name": "场景10: 组合连击",
            "description": "展示完整的武术组合动作（拳-挡-踢）",
            "action": "combo",
            "duration": 240,
            "overlay": "Combo Attack!"
        },
        {
            "name": "场景11: 结束待机",
            "description": "演示结束，回到待机状态",
            "action": "idle",
            "duration": 100,
            "overlay": "Demo Complete!"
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
        
        for step in range(scenario["duration"]):
            obs = controller.step()
            
            threat_detected = controller.detect_threat()
            
            if step % 50 == 0:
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
            
            all_frames.append(img)
            total_steps += 1
            
            time.sleep(0.001)
        
        print()
    
    elapsed_time = time.time() - start_time
    print("=" * 70)
    print("演示完成！")
    print(f"总步数: {total_steps}")
    print(f"运行时间: {elapsed_time:.2f}秒")
    print("=" * 70)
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
        print(f"   总帧数: {len(all_frames)}")
    else:
        print("❌ 没有生成任何帧")


if __name__ == "__main__":
    run_final_demo()

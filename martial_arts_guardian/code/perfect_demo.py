import numpy as np
import time
import os
import cv2
from guardian_controller import GuardianController


def add_text_overlay(img, text, position=(50, 60), font_scale=1.2, color=(255, 255, 255), thickness=3):
    img = img.copy()
    cv2.putText(img, text, position, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
    return img


def run_perfect_demo():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, '..', 'models', 'guardian_robot.xml')
    
    print("=" * 70)
    print("武术保镖机器人 - 完美演示")
    print("Martial Arts Guardian Robot - Perfect Demo")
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
    
    # 定义场景，每个场景有足够的时间展示动作
    demo_scenarios = [
        {
            "name": "1. 待机状态",
            "action": "idle",
            "duration": 100,
            "overlay": "Idle State"
        },
        {
            "name": "2. 右拳攻击",
            "action": "right_punch",
            "duration": 200,
            "overlay": "Right Punch!"
        },
        {
            "name": "3. 待机恢复",
            "action": "idle",
            "duration": 80,
            "overlay": "Recover..."
        },
        {
            "name": "4. 左臂格挡",
            "action": "left_block",
            "duration": 180,
            "overlay": "Left Block!"
        },
        {
            "name": "5. 待机恢复",
            "action": "idle",
            "duration": 80,
            "overlay": "Recover..."
        },
        {
            "name": "6. 右腿踢击",
            "action": "right_kick",
            "duration": 220,
            "overlay": "Right Kick!"
        },
        {
            "name": "7. 待机恢复",
            "action": "idle",
            "duration": 80,
            "overlay": "Recover..."
        },
        {
            "name": "8. 防御姿态",
            "action": "defend",
            "duration": 150,
            "overlay": "Defense!"
        },
        {
            "name": "9. 待机恢复",
            "action": "idle",
            "duration": 80,
            "overlay": "Recover..."
        },
        {
            "name": "10. 组合连击",
            "action": "combo",
            "duration": 300,
            "overlay": "Combo Attack!"
        },
        {
            "name": "11. 结束待机",
            "action": "idle",
            "duration": 120,
            "overlay": "Demo Complete!"
        }
    ]
    
    total_steps = 0
    
    for scenario_idx, scenario in enumerate(demo_scenarios):
        print(f"\n场景 {scenario['name']}")
        controller.step(scenario["action"])
        
        for step in range(scenario["duration"]):
            obs = controller.step()
            
            if step % 60 == 0:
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
            img = add_text_overlay(img, scenario["overlay"], position=(50, 70), font_scale=1.2)
            
            # 添加场景信息
            scene_info = f"Scene {scenario_idx + 1}/{len(demo_scenarios)}"
            img = add_text_overlay(img, scene_info, position=(50, 120), font_scale=0.7, color=(200, 200, 200), thickness=2)
            
            # 添加动作信息
            action_info = f"Action: {controller.current_action.upper()}"
            img = add_text_overlay(img, action_info, position=(50, 160), font_scale=0.6, color=(180, 180, 180), thickness=2)
            
            all_frames.append(img)
            total_steps += 1
    
    print(f"\n总步数: {total_steps}")
    
    # 保存视频
    if all_frames:
        print("\n正在保存视频...")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(video_path, fourcc, 30, (width, height))
        
        for frame in all_frames:
            out.write(frame)
        
        out.release()
        print(f"✅ 视频已保存到: {video_path}")
        print(f"   总帧数: {len(all_frames)}")
        print(f"   视频时长: {len(all_frames)/30:.1f}秒")
    
    print("\n演示完成！")


if __name__ == "__main__":
    run_perfect_demo()

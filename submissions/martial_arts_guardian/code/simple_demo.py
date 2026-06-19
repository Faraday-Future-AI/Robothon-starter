import numpy as np
import time
import os
import cv2
from guardian_controller import GuardianController


def generate_simple_frames(model, data, num_frames=100):
    import mujoco
    frames = []
    
    try:
        scene = mujoco.MjvScene(model, 1000)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0, 0, 0.5]
        camera.distance = 3.5
        camera.elevation = -15
        camera.azimuth = 45
        option = mujoco.MjvOption()
        
        width, height = 1280, 720
        ctx = mujoco.GLContext(width, height)
        ctx.make_current()
        context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        viewport = mujoco.MjrRect(0, 0, width, height)
        
        for _ in range(num_frames):
            mujoco.mj_forward(model, data)
            mujoco.mjv_updateScene(
                model, data, option, None, camera,
                mujoco.mjtCatBit.mjCAT_ALL, scene
            )
            mujoco.mjr_render(viewport, scene, context)
            
            img = np.zeros((height, width, 3), dtype=np.uint8)
            mujoco.mjr_readPixels(img, None, viewport, context)
            img = np.flipud(img)
            frames.append(img.copy())
            
            mujoco.mj_step(model, data)
            
        return frames
    except Exception as e:
        print(f"渲染失败: {e}")
        return None


def run_simple_demo():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, '..', 'models', 'guardian_robot.xml')
    
    print("=" * 70)
    print("武术保镖机器人 - 简化版演示")
    print("Martial Arts Guardian Robot - Simple Demo")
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
    
    demo_scenarios = [
        {
            "name": "场景1: 待机与平衡控制",
            "description": "机器人保持平衡，进入待机状态",
            "action": "idle",
            "duration": 200,
            "overlay": "Idle & Balance Control"
        },
        {
            "name": "场景2: 右拳攻击",
            "description": "机器人执行快速右直拳攻击",
            "action": "right_punch",
            "duration": 150,
            "overlay": "Right Punch Attack"
        },
        {
            "name": "场景3: 左臂格挡",
            "description": "机器人抬起左臂进行防御格挡",
            "action": "left_block",
            "duration": 120,
            "overlay": "Left Arm Block"
        },
        {
            "name": "场景4: 右腿踢击",
            "description": "机器人使用右腿进行高踢攻击",
            "action": "right_kick",
            "duration": 180,
            "overlay": "Right Leg Kick"
        },
        {
            "name": "场景5: 威胁检测与防御",
            "description": "检测到威胁时进入防御姿态",
            "action": "defend",
            "duration": 150,
            "overlay": "Threat Detection & Defense",
            "move_threat": True
        },
        {
            "name": "场景6: 组合连击",
            "description": "展示完整的武术组合动作（拳-挡-踢）",
            "action": "combo",
            "duration": 250,
            "overlay": "Combo Attack (Punch-Block-Kick)"
        }
    ]
    
    all_frames = []
    total_steps = 0
    start_time = time.time()
    
    try:
        import mujoco
        scene = mujoco.MjvScene(controller.model, 1000)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0, 0, 0.5]
        camera.distance = 3.5
        camera.elevation = -15
        camera.azimuth = 45
        option = mujoco.MjvOption()
        
        width, height = 1280, 720
        ctx = mujoco.GLContext(width, height)
        ctx.make_current()
        context = mujoco.MjrContext(controller.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        viewport = mujoco.MjrRect(0, 0, width, height)
        
        for scenario_idx, scenario in enumerate(demo_scenarios):
            print("-" * 70)
            print(scenario["name"])
            print("-" * 70)
            print(scenario["description"])
            print()
            
            controller.step(scenario["action"])
            
            if "move_threat" in scenario and scenario["move_threat"]:
                controller.set_threat_position(np.array([0.8, 0, 0.8]))
            
            for step in range(scenario["duration"]):
                obs = controller.step()
                
                threat_detected = controller.detect_threat()
                if threat_detected and step % 30 == 0:
                    dist = np.linalg.norm(controller.threat_position - obs['torso_position'])
                    print(f"  [威胁警告] 距离: {dist:.2f}m | 位置: {controller.threat_position}")
                
                if step % 50 == 0:
                    print(f"  进度: {step/scenario['duration']*100:.0f}% | 动作: {controller.current_action}")
                
                mujoco.mjv_updateScene(
                    controller.model, controller.data, option, None, camera,
                    mujoco.mjtCatBit.mjCAT_ALL, scene
                )
                mujoco.mjr_render(viewport, scene, context)
                
                img = np.zeros((height, width, 3), dtype=np.uint8)
                mujoco.mjr_readPixels(img, None, viewport, context)
                img = np.flipud(img)
                
                img = img.copy()
                cv2.putText(img, scenario["overlay"], (50, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
                
                status_text = f"Action: {controller.current_action} | Step: {step+1}/{scenario['duration']}"
                cv2.putText(img, status_text, (50, 100), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
                
                if threat_detected:
                    cv2.putText(img, "⚠️ THREAT DETECTED!", (50, 140), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                all_frames.append(img)
                
                total_steps += 1
            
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
            print(f"视频已保存到: {video_path}")
        else:
            print("没有生成任何帧")
            
    except Exception as e:
        print(f"渲染时出错: {e}")
        import traceback
        traceback.print_exc()
        print("\n尝试运行无可视化版本...")
        run_basic_demo(controller, demo_scenarios)


def run_basic_demo(controller, demo_scenarios):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, '..', 'models', 'guardian_robot.xml')
    
    controller.reset()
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
            controller.set_threat_position(np.array([0.8, 0, 0.8]))
        
        for step in range(scenario["duration"]):
            obs = controller.step()
            
            threat_detected = controller.detect_threat()
            if threat_detected and step % 30 == 0:
                dist = np.linalg.norm(controller.threat_position - obs['torso_position'])
                print(f"  [威胁警告] 距离: {dist:.2f}m | 位置: {controller.threat_position}")
            
            if step % 50 == 0:
                print(f"  进度: {step/scenario['duration']*100:.0f}% | 动作: {controller.current_action}")
            
            total_steps += 1
        
        print()
    
    elapsed_time = time.time() - start_time
    print("=" * 70)
    print("演示完成！")
    print(f"总步数: {total_steps}")
    print(f"运行时间: {elapsed_time:.2f}秒")
    print(f"平均步速: {total_steps/elapsed_time:.1f} steps/sec")
    print("=" * 70)
    
    print()
    print("提示: 由于环境限制，无法生成可视化视频")
    print("你可以使用 MuJoCo 的内置查看器手动录制视频")
    print("或在有图形界面的环境中运行此脚本")


if __name__ == "__main__":
    run_simple_demo()

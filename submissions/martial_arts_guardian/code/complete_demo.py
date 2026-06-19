import numpy as np
import time
import os
from guardian_controller import GuardianController

def run_simulation_demo():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, '..', 'models', 'guardian_robot.xml')
    
    print("=" * 70)
    print("武术保镖机器人 - 完整演示")
    print("Martial Arts Guardian Robot - Complete Demo")
    print("=" * 70)
    print()
    
    controller = GuardianController(model_path)
    controller.reset()
    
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
            "duration": 200
        },
        {
            "name": "场景2: 右拳攻击",
            "description": "机器人执行快速右直拳攻击",
            "action": "right_punch",
            "duration": 150
        },
        {
            "name": "场景3: 左臂格挡",
            "description": "机器人抬起左臂进行防御格挡",
            "action": "left_block",
            "duration": 120
        },
        {
            "name": "场景4: 右腿踢击",
            "description": "机器人使用右腿进行高踢攻击",
            "action": "right_kick",
            "duration": 180
        },
        {
            "name": "场景5: 威胁检测与防御",
            "description": "检测到威胁时进入防御姿态",
            "action": "defend",
            "duration": 150,
            "move_threat": True
        },
        {
            "name": "场景6: 组合连击",
            "description": "展示完整的武术组合动作（拳-挡-踢）",
            "action": "combo",
            "duration": 250
        }
    ]
    
    total_steps = 0
    start_time = time.time()
    
    for scenario in demo_scenarios:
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
            time.sleep(0.001)
        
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

if __name__ == "__main__":
    run_simulation_demo()

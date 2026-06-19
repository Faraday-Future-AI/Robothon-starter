import numpy as np
import time
import os
from guardian_controller import GuardianController

def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, '..', 'models', 'guardian_robot.xml')
    
    print("=" * 60)
    print("武术保镖机器人 - Martial Arts Guardian Robot")
    print("=" * 60)
    print(f"模型路径: {model_path}")
    print()
    
    if not os.path.exists(model_path):
        print(f"错误: 找不到模型文件 {model_path}")
        return
    
    controller = GuardianController(model_path)
    controller.reset()
    
    print("机器人初始化完成！")
    print()
    print("可用动作:")
    print("  idle      - 待机状态")
    print("  right_punch  - 右拳攻击")
    print("  left_block   - 左拳格挡")
    print("  right_kick   - 右腿踢击")
    print("  combo        - 组合连击")
    print("  defend       - 防御姿态")
    print("  quit         - 退出程序")
    print()
    
    try:
        while True:
            action = input("请输入动作命令 (或按回车连续运行): ").strip().lower()
            
            if action == 'quit':
                print("程序退出")
                break
            
            if action in ['idle', 'right_punch', 'left_block', 'right_kick', 'combo', 'defend']:
                print(f"执行动作: {action}")
                obs = controller.step(action)
                for _ in range(100):
                    obs = controller.step()
                    
                    threat = controller.detect_threat()
                    if threat:
                        print(f"⚠️  检测到威胁！距离: {np.linalg.norm(controller.threat_position - obs['torso_position']):.2f}m")
                    
                    time.sleep(0.002)
            else:
                print("连续运行模式 (按 Ctrl+C 停止)...")
                try:
                    for i in range(500):
                        if i % 100 == 0:
                            if i % 200 == 0:
                                controller.step('right_punch')
                            else:
                                controller.step('left_block')
                        else:
                            controller.step()
                        
                        if i % 50 == 0:
                            print(f"步骤 {i}, 当前状态: {controller.current_action}")
                        
                        threat = controller.detect_threat()
                        if threat:
                            print(f"⚠️  威胁位置: {controller.threat_position}")
                        
                        time.sleep(0.002)
                except KeyboardInterrupt:
                    print("\n停止运行")
            
            sensors = controller.get_sensor_data()
            print(f"传感器数据 - 躯干位置: {controller.data.qpos[:3]}")
            
    except KeyboardInterrupt:
        print("\n程序结束")

if __name__ == "__main__":
    main()

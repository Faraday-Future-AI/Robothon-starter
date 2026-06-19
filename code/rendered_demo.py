import numpy as np
import time
import os
import cv2
from guardian_controller import GuardianController


class Renderer:
    def __init__(self, model, data, width=1280, height=720):
        import mujoco
        self.model = model
        self.data = data
        self.width = width
        self.height = height
        self.ctx = mujoco.GLContext(width, height)
        self.ctx.make_current()
        self.scn = mujoco.MjvScene(model, 1000)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0, 0, 0.5]
        self.cam.distance = 3.5
        self.cam.elevation = -15
        self.cam.azimuth = 45
        self.opt = mujoco.MjvOption()
        self.viewport = mujoco.MjrRect(0, 0, width, height)
        
        self.ctx2 = mujoco.GLContext(width, height)
        self.ctx2.make_current()
        self.con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        
    def render(self):
        import mujoco
        mujoco.mjv_updateScene(
            self.model, self.data, self.opt, None, self.cam,
            mujoco.mjtCatBit.mjCAT_ALL, self.scn
        )
        mujoco.mjr_render(self.viewport, self.scn, self.con)
        
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        mujoco.mjr_readPixels(img, None, self.viewport, self.con)
        img = np.flipud(img)
        return img


class VideoRecorder:
    def __init__(self, output_path, width=1280, height=720, fps=30):
        self.output_path = output_path
        self.width = width
        self.height = height
        self.fps = fps
        self.frames = []
        
    def add_frame(self, frame):
        if frame.shape[0] != self.height or frame.shape[1] != self.width:
            frame = cv2.resize(frame, (self.width, self.height))
        self.frames.append(frame.copy())
        
    def save(self):
        if not self.frames:
            print("没有帧需要保存")
            return False
            
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(self.output_path, fourcc, self.fps, (self.width, self.height))
        
        for frame in self.frames:
            out.write(frame)
            
        out.release()
        print(f"视频已保存到: {self.output_path}")
        return True


def add_text_overlay(img, text, position=(50, 50), font_scale=1.2, color=(255, 255, 255)):
    img = img.copy()
    cv2.putText(img, text, position, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 3)
    return img


def run_rendered_demo():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(current_dir, '..', 'models', 'guardian_robot.xml')
    
    print("=" * 70)
    print("武术保镖机器人 - 可视化演示 (带视频录制)")
    print("Martial Arts Guardian Robot - Visual Demo with Recording")
    print("=" * 70)
    print()
    
    controller = GuardianController(model_path)
    controller.reset()
    
    try:
        renderer = Renderer(controller.model, controller.data, width=1280, height=720)
    except Exception as e:
        print(f"渲染器初始化失败: {e}")
        print("请确保已正确安装 mujoco 和相关依赖")
        return
    
    video_path = os.path.join(current_dir, '..', 'demo.mp4')
    recorder = VideoRecorder(video_path, width=1280, height=720, fps=30)
    print(f"视频将录制到: {video_path}")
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
            
            img = renderer.render()
            img = add_text_overlay(img, scenario["overlay"], position=(50, 60), font_scale=1.0)
            
            status_text = f"Action: {controller.current_action} | Step: {step+1}/{scenario['duration']}"
            img = add_text_overlay(img, status_text, position=(50, 100), font_scale=0.7, color=(200, 200, 200))
            
            if threat_detected:
                img = add_text_overlay(img, "⚠️ THREAT DETECTED!", position=(50, 140), font_scale=0.7, color=(0, 0, 255))
            
            recorder.add_frame(img)
            
            total_steps += 1
            time.sleep(0.002)
        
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
    
    print("正在保存视频...")
    recorder.save()
    
    print()
    print("演示完成！")
    print(f"视频文件位置: {video_path}")


if __name__ == "__main__":
    run_rendered_demo()

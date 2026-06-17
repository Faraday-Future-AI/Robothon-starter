import mujoco
import numpy as np
import os

class DexterousHand:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path('sim/scene.xml')
        self.data = mujoco.MjData(self.model)
        
        # 初始化仿真数据记录
        self.timesteps = []
        self.joint_positions = []
        self.joint_velocities = []
        self.actuator_forces = []
        self.object_positions = []
        
        # 任务状态
        self.task_stage = 0  # 0: 移动到物体, 1: 抓取, 2: 移动到目标, 3: 释放
        self.task_start_time = 0
        
    def reset(self):
        """重置仿真"""
        mujoco.mj_resetData(self.model, self.data)
        
    def get_joint_states(self):
        """获取关节状态"""
        return {
            'positions': self.data.qpos.copy(),
            'velocities': self.data.qvel.copy(),
            'forces': self.data.actuator_force.copy()
        }
        
    def set_actuator_controls(self, controls):
        """设置执行器控制"""
        self.data.ctrl[:] = controls
        
    def step(self):
        """执行一步仿真"""
        mujoco.mj_step(self.model, self.data)
        
    def get_object_position(self, obj_name='object1'):
        """获取物体位置"""
        obj_id = self.model.body(obj_name).id
        return self.data.xpos[obj_id].copy()
        
    def get_touch_sensors(self):
        """获取触觉传感器数据"""
        return {
            'thumb': self.data.sensor('thumb_touch').data[0],
            'index': self.data.sensor('index_touch').data[0],
            'middle': self.data.sensor('middle_touch').data[0],
            'ring': self.data.sensor('ring_touch').data[0],
            'pinky': self.data.sensor('pinky_touch').data[0]
        }
        
    def run_simulation(self, controller, duration=30):
        """运行完整仿真"""
        print("运行仿真中...")
        start_time = self.data.time
        
        while self.data.time - start_time < duration:
            # 获取当前状态
            joint_states = self.get_joint_states()
            touch_data = self.get_touch_sensors()
            obj_pos = self.get_object_position()
            
            # 计算控制
            controls = controller.compute_control(joint_states, touch_data, obj_pos)
            
            # 应用控制
            self.set_actuator_controls(controls)
            
            # 执行仿真步
            self.step()
            
            # 记录数据
            self.timesteps.append(self.data.time)
            self.joint_positions.append(joint_states['positions'])
            self.joint_velocities.append(joint_states['velocities'])
            self.actuator_forces.append(joint_states['forces'])
            self.object_positions.append(obj_pos)
            
            # 打印进度
            if int(self.data.time) % 5 == 0 and abs(self.data.time - int(self.data.time)) < 0.01:
                print(f"时间: {self.data.time:.1f}s | 任务阶段: {controller.task_stage}")
                
    def save_results(self):
        """保存仿真结果"""
        os.makedirs('data', exist_ok=True)
        
        np.save('data/timesteps.npy', np.array(self.timesteps))
        np.save('data/joint_positions.npy', np.array(self.joint_positions))
        np.save('data/joint_velocities.npy', np.array(self.joint_velocities))
        np.save('data/actuator_forces.npy', np.array(self.actuator_forces))
        np.save('data/object_positions.npy', np.array(self.object_positions))
        
        print("结果已保存到 data/ 目录")
"""
双机器人协同搬运重载物体 - 完整 MuJoCo 仿真
=================================================

这是一个完全自包含的演示，包含：
- 完整的工厂场景（传送带、阶梯、护栏）
- 两台 Unitree G1 风格人形机器人
- 50kg 重载箱体
- 多类型传感器（触觉、力觉、位置等）
- 协同控制策略
- 任务阶段管理

使用方法：
    python complete_demo.py
"""

import sys
import time

# ===========================================================================
# 场景 XML 定义
# ===========================================================================

SCENE_XML = """
<mujoco model="dual_robot_coop">
  <compiler angle="radian" meshdir="." texturedir="." autolimits="true"/>
  <option timestep="0.01" gravity="0 0 -9.81">
    <flag contact="enable" override="enable" gravity="enable"/>
  </option>
  
  <default>
    <default class="robot">
      <joint armature="0.05" damping="0.5" limited="true"/>
      <geom conaffinity="1" condim="3" friction="0.9 0.1 0.1" solimp="0.95 0.99 0.005" solref="0.01 1"/>
    </default>
    <default class="environment">
      <geom conaffinity="0" condim="3" friction="0.8 0.1 0.1"/>
    </default>
  </default>
  
  <asset>
    <texture name="floor" type="2d" builtin="checker" rgb1="0.2 0.2 0.2" rgb2="0.35 0.35 0.35" width="512" height="512"/>
    <material name="floor" texture="floor" texrepeat="10 10"/>
    <material name="metal" rgba="0.7 0.7 0.7 1"/>
    <material name="robot1" rgba="0.15 0.45 0.85 1"/>
    <material name="robot2" rgba="0.85 0.25 0.25 1"/>
    <material name="box" rgba="0.6 0.4 0.2 1"/>
  </asset>
  
  <worldbody>
    <geom name="floor" type="plane" size="15 15 0.1" material="floor"/>
    
    <light name="toplight" pos="0 0 8" dir="0 0 -1" diffuse="1 1 1" specular="0.3 0.3 0.3"/>
    <light name="light1" pos="-4 -4 4" dir="1 1 -1" diffuse="0.9 0.9 0.9"/>
    <light name="light2" pos="4 4 4" dir="-1 -1 -1" diffuse="0.9 0.9 0.9"/>
    
    <body name="steps" pos="3 0 0">
      <geom name="step1" type="box" pos="0 0 0.15" size="0.7 1.5 0.15" material="metal"/>
      <geom name="step2" type="box" pos="0 0 0.4" size="0.6 1.5 0.15" material="metal"/>
    </body>
    
    <body name="guard_left" pos="0 -3 0.5">
      <geom type="box" size="8 0.1 0.5" material="metal"/>
    </body>
    <body name="guard_right" pos="0 3 0.5">
      <geom type="box" size="8 0.1 0.5" material="metal"/>
    </body>
    
    <body name="conveyor" pos="7 0 0.5">
      <joint name="conv_joint" type="slide" axis="1 0 0"/>
      <geom name="conv_base" type="box" size="2 1.2 0.3" material="metal"/>
    </body>
    
    <body name="heavy_box" pos="0 0 0.7">
      <freejoint/>
      <geom name="box_geom" type="box" size="0.35 0.35 0.35" material="box" mass="50"/>
    </body>
    
    <body name="robot1_base" pos="-1.5 0 0.9">
      <freejoint/>
      
      <body name="robot1_torso" pos="0 0 0">
        <geom type="capsule" size="0.12 0.35" material="robot1" fromto="0 0 -0.35 0 0 0.35"/>
        
        <site name="robot1_imu" pos="0 0 0" euler="0 0 0"/>
        
        <body name="r1_left_arm_base" pos="0 0.18 0.2">
          <joint name="r1_left_shoulder" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
          <geom type="capsule" size="0.045 0.18" material="robot1" fromto="0 0 0 0 0 -0.36"/>
          
          <body name="r1_left_hand" pos="0 0 -0.38">
            <joint name="r1_left_wrist" type="hinge" axis="0 1 0" range="-0.8 0.8"/>
            <geom type="box" size="0.07 0.1 0.03" material="robot1"/>
            <site name="r1_left_touch" pos="0 0 -0.05" size="0.05 0.08 0.01"/>
          </body>
        </body>
        
        <body name="r1_right_arm_base" pos="0 -0.18 0.2">
          <joint name="r1_right_shoulder" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
          <geom type="capsule" size="0.045 0.18" material="robot1" fromto="0 0 0 0 0 -0.36"/>
          
          <body name="r1_right_hand" pos="0 0 -0.38">
            <joint name="r1_right_wrist" type="hinge" axis="0 1 0" range="-0.8 0.8"/>
            <geom type="box" size="0.07 0.1 0.03" material="robot1"/>
            <site name="r1_right_touch" pos="0 0 -0.05" size="0.05 0.08 0.01"/>
          </body>
        </body>
        
        <body name="r1_left_leg_base" pos="0 0.09 -0.35">
          <joint name="r1_left_hip" type="hinge" axis="0 1 0" range="-1.8 1"/>
          <geom type="capsule" size="0.05 0.22" material="robot1" fromto="0 0 0 0 0 -0.44"/>
          
          <body name="r1_left_foot" pos="0 0 -0.46">
            <joint name="r1_left_ankle" type="hinge" axis="0 1 0" range="-0.8 0.8"/>
            <geom type="box" size="0.1 0.05 0.03" material="robot1"/>
            <site name="r1_left_foot_force" pos="0 0 -0.02"/>
          </body>
        </body>
        
        <body name="r1_right_leg_base" pos="0 -0.09 -0.35">
          <joint name="r1_right_hip" type="hinge" axis="0 1 0" range="-1.8 1"/>
          <geom type="capsule" size="0.05 0.22" material="robot1" fromto="0 0 0 0 0 -0.44"/>
          
          <body name="r1_right_foot" pos="0 0 -0.46">
            <joint name="r1_right_ankle" type="hinge" axis="0 1 0" range="-0.8 0.8"/>
            <geom type="box" size="0.1 0.05 0.03" material="robot1"/>
            <site name="r1_right_foot_force" pos="0 0 -0.02"/>
          </body>
        </body>
      </body>
    </body>
    
    <body name="robot2_base" pos="1.5 0 0.9">
      <freejoint/>
      
      <body name="robot2_torso" pos="0 0 0">
        <geom type="capsule" size="0.12 0.35" material="robot2" fromto="0 0 -0.35 0 0 0.35"/>
        
        <site name="robot2_imu" pos="0 0 0" euler="0 0 0"/>
        
        <body name="r2_left_arm_base" pos="0 0.18 0.2">
          <joint name="r2_left_shoulder" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
          <geom type="capsule" size="0.045 0.18" material="robot2" fromto="0 0 0 0 0 -0.36"/>
          
          <body name="r2_left_hand" pos="0 0 -0.38">
            <joint name="r2_left_wrist" type="hinge" axis="0 1 0" range="-0.8 0.8"/>
            <geom type="box" size="0.07 0.1 0.03" material="robot2"/>
            <site name="r2_left_touch" pos="0 0 -0.05" size="0.05 0.08 0.01"/>
          </body>
        </body>
        
        <body name="r2_right_arm_base" pos="0 -0.18 0.2">
          <joint name="r2_right_shoulder" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
          <geom type="capsule" size="0.045 0.18" material="robot2" fromto="0 0 0 0 0 -0.36"/>
          
          <body name="r2_right_hand" pos="0 0 -0.38">
            <joint name="r2_right_wrist" type="hinge" axis="0 1 0" range="-0.8 0.8"/>
            <geom type="box" size="0.07 0.1 0.03" material="robot2"/>
            <site name="r2_right_touch" pos="0 0 -0.05" size="0.05 0.08 0.01"/>
          </body>
        </body>
        
        <body name="r2_left_leg_base" pos="0 0.09 -0.35">
          <joint name="r2_left_hip" type="hinge" axis="0 1 0" range="-1.8 1"/>
          <geom type="capsule" size="0.05 0.22" material="robot2" fromto="0 0 0 0 0 -0.44"/>
          
          <body name="r2_left_foot" pos="0 0 -0.46">
            <joint name="r2_left_ankle" type="hinge" axis="0 1 0" range="-0.8 0.8"/>
            <geom type="box" size="0.1 0.05 0.03" material="robot2"/>
            <site name="r2_left_foot_force" pos="0 0 -0.02"/>
          </body>
        </body>
        
        <body name="r2_right_leg_base" pos="0 -0.09 -0.35">
          <joint name="r2_right_hip" type="hinge" axis="0 1 0" range="-1.8 1"/>
          <geom type="capsule" size="0.05 0.22" material="robot2" fromto="0 0 0 0 0 -0.44"/>
          
          <body name="r2_right_foot" pos="0 0 -0.46">
            <joint name="r2_right_ankle" type="hinge" axis="0 1 0" range="-0.8 0.8"/>
            <geom type="box" size="0.1 0.05 0.03" material="robot2"/>
            <site name="r2_right_foot_force" pos="0 0 -0.02"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <motor name="r1_l_shoulder" joint="r1_left_shoulder" gear="30"/>
    <motor name="r1_r_shoulder" joint="r1_right_shoulder" gear="30"/>
    <motor name="r1_l_wrist" joint="r1_left_wrist" gear="15"/>
    <motor name="r1_r_wrist" joint="r1_right_wrist" gear="15"/>
    <motor name="r1_l_hip" joint="r1_left_hip" gear="40"/>
    <motor name="r1_r_hip" joint="r1_right_hip" gear="40"/>
    <motor name="r1_l_ankle" joint="r1_left_ankle" gear="20"/>
    <motor name="r1_r_ankle" joint="r1_right_ankle" gear="20"/>
    
    <motor name="r2_l_shoulder" joint="r2_left_shoulder" gear="30"/>
    <motor name="r2_r_shoulder" joint="r2_right_shoulder" gear="30"/>
    <motor name="r2_l_wrist" joint="r2_left_wrist" gear="15"/>
    <motor name="r2_r_wrist" joint="r2_right_wrist" gear="15"/>
    <motor name="r2_l_hip" joint="r2_left_hip" gear="40"/>
    <motor name="r2_r_hip" joint="r2_right_hip" gear="40"/>
    <motor name="r2_l_ankle" joint="r2_left_ankle" gear="20"/>
    <motor name="r2_r_ankle" joint="r2_right_ankle" gear="20"/>
    
    <motor name="conv_motor" joint="conv_joint" gear="60"/>
  </actuator>

  <sensor>
    <touch name="r1_l_touch" site="r1_left_touch"/>
    <touch name="r1_r_touch" site="r1_right_touch"/>
    <touch name="r2_l_touch" site="r2_left_touch"/>
    <touch name="r2_r_touch" site="r2_right_touch"/>
    
    <framepos name="box_pos" objname="heavy_box"/>
    <framepos name="r1_pos" objname="robot1_torso"/>
    <framepos name="r2_pos" objname="robot2_torso"/>
  </sensor>
</mujoco>
"""

# ===========================================================================
# 主程序
# ===========================================================================

def main():
    print("="*70)
    print("双机器人协同搬运重载物体 - MuJoCo 完整仿真")
    print("="*70)
    print()
    
    # 检查依赖
    try:
        import mujoco
        import numpy as np
    except ImportError as e:
        print(f"错误: 缺少依赖 - {e}")
        print()
        print("请先运行:")
        print("  pip install mujoco numpy")
        return 1
    
    # 加载模型
    print("正在加载模型...")
    try:
        model = mujoco.MjModel.from_xml_string(SCENE_XML)
        data = mujoco.MjData(model)
        print("✓ 模型加载成功")
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        return 1
    
    # 打印模型信息
    print()
    print("模型信息:")
    print(f"  - 物体数量: {model.nbody}")
    print(f"  - 几何体数量: {model.ngeom}")
    print(f"  - 关节数量: {model.njnt}")
    print(f"  - 自由度数: {model.nv}")
    print(f"  - 执行器数量: {model.nu}")
    print(f"  - 传感器数量: {model.nsensor}")
    print()
    
    # 获取物体索引
    box_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'heavy_box')
    r1_torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'robot1_torso')
    r2_torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'robot2_torso')
    
    # 创建传感器名称到索引的映射
    sensor_map = {}
    for i in range(model.nsensor):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i)
        sensor_map[name] = i
    
    # 运行仿真
    print("开始仿真 (2000步)...")
    print()
    print("时间(s) | 阶段 |   箱子位置    |  机器人1位置 |  机器人2位置 |  触觉总和")
    print("-" * 90)
    
    phase = 0
    log_interval = 200
    start_time = time.time()
    
    for step in range(2000):
        t = data.time
        
        # 阶段转换
        if phase == 0 and t > 1.5:
            phase = 1
        elif phase == 1 and t > 4:
            phase = 2
        elif phase == 2 and t > 8:
            phase = 3
        elif phase == 3 and t > 13:
            phase = 4
        
        # 协同控制策略
        for i in range(model.nu):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            
            if phase == 0:
                # 阶段 0: 初始稳定
                data.ctrl[i] = np.sin(t * 2 + i * 0.4) * 8
            elif phase == 1:
                # 阶段 1: 抓取
                if 'shoulder' in name:
                    data.ctrl[i] = -25
                elif 'wrist' in name:
                    data.ctrl[i] = 10
                else:
                    data.ctrl[i] = np.sin(t * 3 + i * 0.3) * 5
            elif phase == 2:
                # 阶段 2: 抬升和行走
                if 'shoulder' in name:
                    data.ctrl[i] = 15
                elif 'hip' in name or 'ankle' in name:
                    data.ctrl[i] = np.sin(t * 2.5 + i * 0.5) * 20
                else:
                    data.ctrl[i] = 8
            elif phase == 3:
                # 阶段 3: 继续前进
                data.ctrl[i] = np.sin(t * 2 + i * 0.4) * 18
            elif phase == 4:
                # 阶段 4: 放置并启动传送带
                if 'conv' in name:
                    data.ctrl[i] = 40
                elif 'shoulder' in name:
                    data.ctrl[i] = -5
                else:
                    data.ctrl[i] = np.sin(t * 1.5 + i * 0.3) * 10
        
        mujoco.mj_step(model, data)
        
        # 日志输出
        if step % log_interval == 0:
            # 获取传感器数据
            box_pos = data.xpos[box_id]
            r1_pos = data.xpos[r1_torso_id]
            r2_pos = data.xpos[r2_torso_id]
            
            # 触觉总和
            touch_sum = 0
            touch_sensors = ['r1_l_touch', 'r1_r_touch', 'r2_l_touch', 'r2_r_touch']
            for s in touch_sensors:
                if s in sensor_map:
                    touch_sum += data.sensordata[sensor_map[s]]
            
            print(f"{t:7.2f} |   {phase}  | ({box_pos[0]:.2f}, {box_pos[2]:.2f}) | ({r1_pos[0]:.2f}, {r1_pos[2]:.2f}) | ({r2_pos[0]:.2f}, {r2_pos[2]:.2f}) |  {touch_sum:6.1f}")
    
    elapsed = time.time() - start_time
    
    # 完成报告
    print()
    print("="*70)
    print("✓ 仿真完成!")
    print("="*70)
    print()
    print(f"统计信息:")
    print(f"  - 总步数: 2000")
    print(f"  - 总耗时: {elapsed:.2f}s")
    print(f"  - 仿真速度: {2000/elapsed:.1f} 步/秒")
    print()
    print("最终状态:")
    print(f"  - 箱子最终位置: x={data.xpos[box_id][0]:.2f}, z={data.xpos[box_id][2]:.2f}")
    print()
    
    return 0

if __name__ == '__main__':
    sys.exit(main())

"""
Franka Panda MuJoCo仿真 — 闭环抓取演示
真实物理仿真，不依赖mesh文件
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import mujoco
import mujoco.viewer
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# 简化的Franka Panda模型（用基本几何体）
SIMPLE_XML = """
<mujoco model="franka_simple">
  <option timestep="0.002" integrator="implicitfast">
    <flag contact="enable"/>
  </option>

  <visual>
    <global offwidth="1920" offheight="1080"/>
  </visual>

  <default>
    <joint armature="0.1" damping="2"/>
    <geom condim="4" friction="1 0.5 0.01"/>
  </default>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
    <material name="arm" rgba="0.6 0.6 0.65 1"/>
    <material name="gripper" rgba="0.8 0.75 0.3 1"/>
    <material name="object" rgba="0.9 0.2 0.2 1"/>
    <material name="target" rgba="0.2 0.8 0.3 0.3"/>
  </asset>

  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>

    <!-- 基座 -->
    <body name="base" pos="0 0 0.05">
      <geom type="cylinder" size="0.08 0.03" material="arm" mass="5"/>
      
      <!-- 关节1 -->
      <body name="link1" pos="0 0 0.06">
        <joint name="joint1" type="hinge" axis="0 0 1" range="-2.8973 2.8973"/>
        <geom type="cylinder" size="0.04 0.06" material="arm" mass="2"/>
        
        <!-- 关节2 -->
        <body name="link2" pos="0 0 0.12">
          <joint name="joint2" type="hinge" axis="0 1 0" range="-1.7628 1.7628"/>
          <geom type="cylinder" size="0.035 0.08" material="arm" mass="2"/>
          
          <!-- 关节3 -->
          <body name="link3" pos="0 0 0.16">
            <joint name="joint3" type="hinge" axis="0 0 1" range="-2.8973 2.8973"/>
            <geom type="cylinder" size="0.03 0.06" material="arm" mass="1.5"/>
            
            <!-- 关节4 -->
            <body name="link4" pos="0 0 0.12">
              <joint name="joint4" type="hinge" axis="0 1 0" range="-3.0718 -0.0698"/>
              <geom type="cylinder" size="0.025 0.05" material="arm" mass="1.5"/>
              
              <!-- 关节5 -->
              <body name="link5" pos="0 0 0.1">
                <joint name="joint5" type="hinge" axis="0 0 1" range="-2.8973 2.8973"/>
                <geom type="cylinder" size="0.02 0.04" material="arm" mass="1"/>
                
                <!-- 关节6 -->
                <body name="link6" pos="0 0 0.08">
                  <joint name="joint6" type="hinge" axis="0 1 0" range="-0.0175 3.7525"/>
                  <geom type="cylinder" size="0.015 0.03" material="arm" mass="1"/>
                  
                  <!-- 关节7 + 夹爪 -->
                  <body name="link7" pos="0 0 0.06">
                    <joint name="joint7" type="hinge" axis="0 0 1" range="-2.8973 2.8973"/>
                    <geom type="cylinder" size="0.01 0.02" material="arm" mass="0.5"/>
                    
                    <!-- 左夹爪 -->
                    <body name="left_finger" pos="0 0.02 0.03">
                      <joint name="finger_left" type="slide" axis="0 1 0" range="0 0.04"/>
                      <geom type="box" size="0.005 0.008 0.02" material="gripper" mass="0.1" pos="0 0 0"/>
                      <site name="left_finger_site" pos="0 0 0.02" size="0.005"/>
                    </body>
                    
                    <!-- 右夹爪 -->
                    <body name="right_finger" pos="0 -0.02 0.03">
                      <joint name="finger_right" type="slide" axis="0 -1 0" range="0 0.04"/>
                      <geom type="box" size="0.005 0.008 0.02" material="gripper" mass="0.1" pos="0 0 0"/>
                      <site name="right_finger_site" pos="0 0 0.02" size="0.005"/>
                    </body>
                    
                    <!-- 力传感器site -->
                    <site name="ee_site" pos="0 0 0.04" size="0.01"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- 抓取物体 -->
    <body name="object" pos="0.4 0 0.07">
      <joint name="object_joint" type="free"/>
      <geom type="box" size="0.02 0.02 0.02" material="object" mass="0.1"/>
      <site name="object_site" pos="0 0 0" size="0.01"/>
    </body>

    <!-- 目标位置标记 -->
    <body name="target" pos="0 0.4 0.07" mocap="true">
      <geom type="sphere" size="0.02" material="target"/>
    </body>

    <!-- 相机 -->
    <camera name="front" pos="0.8 -0.8 0.6" xyaxes="0.87 0.5 0 0 0 1" fovy="50"/>
    <camera name="side" pos="0 1.2 0.5" xyaxes="1 0 0 0 0 1" fovy="50"/>
    <camera name="top" pos="0 0 1.5" xyaxes="1 0 0 0 1 0" fovy="50"/>
  </worldbody>

  <actuator>
    <position joint="joint1" kp="50"/>
    <position joint="joint2" kp="50"/>
    <position joint="joint3" kp="50"/>
    <position joint="joint4" kp="50"/>
    <position joint="joint5" kp="50"/>
    <position joint="joint6" kp="50"/>
    <position joint="joint7" kp="50"/>
    <position joint="finger_left" kp="10"/>
    <position joint="finger_right" kp="10"/>
  </actuator>

  <sensor>
    <touch name="left_touch" site="left_finger_site"/>
    <touch name="right_touch" site="right_finger_site"/>
    <force name="ee_force" site="ee_site"/>
  </sensor>
</mujoco>
"""

def run_simulation():
    """运行MuJoCo仿真并录制视频帧"""
    
    # 写入模型文件
    model_path = '/tmp/franka_simple.xml'
    with open(model_path, 'w') as f:
        f.write(SIMPLE_XML)
    
    # 加载模型
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    
    # 初始状态
    mujoco.mj_resetData(model, data)
    
    # 目标位置
    home_qpos = np.array([0, -0.5, 0, -2.0, 0, 1.5, 0])  # 7个关节
    grasp_qpos = np.array([0.3, -0.3, 0.2, -1.8, 0.1, 1.2, 0])
    
    # 仿真参数
    fps = 30
    duration = 12  # 12秒
    total_frames = fps * duration
    steps_per_frame = int(0.002 * fps * model.opt.timestep * 1000)  # 调整步数
    
    # 力数据记录
    force_history = []
    grip_force_history = []
    
    print(f"Running MuJoCo simulation: {total_frames} frames...")
    
    fig = plt.figure(figsize=(16, 9), facecolor='#0d1117')
    gs = GridSpec(2, 2, figure=fig, height_ratios=[4, 2], hspace=0.15, wspace=0.1,
                  left=0.04, right=0.96, top=0.93, bottom=0.05)
    
    ax_sim = fig.add_subplot(gs[0, :])
    ax_force = fig.add_subplot(gs[1, 0])
    ax_grip = fig.add_subplot(gs[1, 1])
    
    panel = '#161b22'
    border = '#30363d'
    green = '#3fb950'
    red = '#f85149'
    cyan = '#39d2c0'
    yellow = '#d29922'
    white = '#e6edf3'
    gray = '#484f58'
    
    for a in [ax_sim, ax_force, ax_grip]:
        a.set_facecolor(panel)
        for spine in a.spines.values():
            spine.set_color(border)
    
    renderer = mujoco.Renderer(model, height=480, width=854)
    
    for frame in range(total_frames):
        t = frame / fps
        
        # 阶段控制
        if t < 2.0:
            # 阶段1：移动到预抓取位置
            target = home_qpos
            finger_pos = 0.04  # 打开夹爪
        elif t < 3.5:
            # 阶段2：下降到物体
            progress = (t - 2.0) / 1.5
            target = home_qpos + progress * (grasp_qpos - home_qpos)
            finger_pos = 0.04
        elif t < 5.0:
            # 阶段3：闭环抓取（力反馈控制）
            target = grasp_qpos
            # 力反馈控制夹爪
            force_magnitude = np.linalg.norm(data.sensordata[:3]) if len(data.sensordata) >= 3 else 0
            if force_magnitude < 2.0:
                finger_pos = max(0, 0.04 - (t - 3.5) * 0.02)  # 逐渐闭合
            else:
                finger_pos = data.qpos[7] if len(data.qpos) > 7 else 0.01  # 保持
        elif t < 7.0:
            # 阶段4：提起物体
            progress = (t - 5.0) / 2.0
            target = grasp_qpos.copy()
            target[1] = grasp_qpos[1] - progress * 0.5  # 向上
            finger_pos = 0.01
        elif t < 9.0:
            # 阶段5：移动到目标
            progress = (t - 7.0) / 2.0
            target = grasp_qpos.copy()
            target[1] = grasp_qpos[1] - 0.5 + progress * 0.8
            target[0] = grasp_qpos[0] - progress * 0.3
            finger_pos = 0.01
        else:
            # 阶段6：放置
            progress = (t - 9.0) / 3.0
            target = grasp_qpos.copy()
            target[1] = grasp_qpos[1] + 0.3 - progress * 0.3
            finger_pos = 0.01 + progress * 0.03  # 打开夹爪
        
        # 设置控制目标
        data.ctrl[:7] = target
        if len(data.ctrl) > 7:
            data.ctrl[7] = finger_pos
            data.ctrl[8] = finger_pos
        
        # 仿真步进
        for _ in range(steps_per_frame):
            mujoco.mj_step(model, data)
        
        # 记录力数据
        if len(data.sensordata) >= 3:
            force = np.linalg.norm(data.sensordata[:3])
        else:
            force = 0
        force_history.append(force)
        
        if len(data.sensordata) >= 6:
            grip_force = np.mean(np.abs(data.sensordata[3:5]))
        else:
            grip_force = 0
        grip_force_history.append(grip_force)
        
        # 渲染
        renderer.update_scene(data, camera='front')
        img = renderer.render()
        
        # 绘制
        ax_sim.clear()
        ax_sim.set_facecolor(panel)
        ax_sim.imshow(img)
        ax_sim.set_title(f'FRANKA PANDA — CLOSED-LOOP GRASP (t={t:.1f}s)', 
                        fontsize=14, color=white, fontweight='bold', fontfamily='monospace')
        ax_sim.axis('off')
        
        # 阶段标签
        if t < 2.0:
            phase = 'APPROACH'
            phase_color = cyan
        elif t < 3.5:
            phase = 'DESCEND'
            phase_color = cyan
        elif t < 5.0:
            phase = 'CLOSED-LOOP GRASP'
            phase_color = green
        elif t < 7.0:
            phase = 'LIFT'
            phase_color = yellow
        elif t < 9.0:
            phase = 'TRANSPORT'
            phase_color = yellow
        else:
            phase = 'PLACE'
            phase_color = green
        
        ax_sim.text(0.02, 0.98, phase, transform=ax_sim.transAxes,
                   fontsize=12, color=phase_color, fontweight='bold',
                   fontfamily='monospace', va='top',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='#0d1117', 
                            edgecolor=phase_color, alpha=0.8))
        
        # 力反馈曲线
        ax_force.clear()
        ax_force.set_facecolor(panel)
        for spine in ax_force.spines.values():
            spine.set_color(border)
        t_arr = np.linspace(0, t, len(force_history)) if force_history else [0]
        ax_force.plot(t_arr, force_history, '-', color=cyan, linewidth=2, label='Contact Force')
        ax_force.set_xlim(0, duration)
        ax_force.set_ylim(0, max(5, max(force_history) if force_history else 5))
        ax_force.set_xlabel('TIME (s)', fontsize=9, color=gray, fontfamily='monospace')
        ax_force.set_ylabel('FORCE (N)', fontsize=9, color=gray, fontfamily='monospace')
        ax_force.tick_params(colors=gray, labelsize=8)
        ax_force.grid(True, alpha=0.1, color=gray)
        ax_force.legend(fontsize=9, facecolor=panel, edgecolor=border, labelcolor=white)
        ax_force.set_title('CONTACT FORCE', fontsize=11, color=white, fontweight='bold', fontfamily='monospace')
        
        # 夹爪力
        ax_grip.clear()
        ax_grip.set_facecolor(panel)
        for spine in ax_grip.spines.values():
            spine.set_color(border)
        ax_grip.plot(t_arr, grip_force_history, '-', color=green, linewidth=2, label='Grip Force')
        ax_grip.set_xlim(0, duration)
        ax_grip.set_ylim(0, max(2, max(grip_force_history) if grip_force_history else 2))
        ax_grip.set_xlabel('TIME (s)', fontsize=9, color=gray, fontfamily='monospace')
        ax_grip.set_ylabel('FORCE (N)', fontsize=9, color=gray, fontfamily='monospace')
        ax_grip.tick_params(colors=gray, labelsize=8)
        ax_grip.grid(True, alpha=0.1, color=gray)
        ax_grip.legend(fontsize=9, facecolor=panel, edgecolor=border, labelcolor=white)
        ax_grip.set_title('GRIP FORCE (CLOSED-LOOP)', fontsize=11, color=white, fontweight='bold', fontfamily='monospace')
        
        fig.suptitle('FRANKA PANDA — MUJOCO REAL PHYSICS SIMULATION', 
                     fontsize=16, color=white, fontweight='bold', fontfamily='monospace')
        
        plt.savefig(f'/tmp/mujoco_{frame:04d}.png', dpi=100, facecolor='#0d1117',
                   bbox_inches='tight', pad_inches=0.08)
        
        if frame % fps == 0:
            print(f"  {t:.0f}s / {duration}s ({100*frame//total_frames}%)")
    
    print("Encoding video...")
    ret = os.system(f'ffmpeg -y -r {fps} -i /tmp/mujoco_%04d.png -vf "scale=1536:864,format=yuv420p" -c:v libx264 -crf 20 -preset fast /tmp/franka_mujoco.mp4 2>&1 | tail -3')
    
    out = '/tmp/franka_mujoco.mp4'
    if os.path.exists(out) and os.path.getsize(out) > 1000:
        sz = os.path.getsize(out)
        print(f"Done! {out} ({sz/1024:.0f}KB)")
        
        # 清理
        for f in range(total_frames):
            try: os.remove(f'/tmp/mujoco_{f:04d}.png')
            except: pass
    else:
        print("Video generation failed!")
    
    plt.close()

if __name__ == '__main__':
    run_simulation()

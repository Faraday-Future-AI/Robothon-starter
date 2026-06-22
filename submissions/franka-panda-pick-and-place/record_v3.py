"""
Franka Panda V3 Demo — 15秒精简对比视频
开环 vs 闭环 + 力反馈实时曲线 + 滑移检测
不依赖MuJoCo，纯matplotlib动画
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import os

def record_v3():
    fps = 30
    duration = 15
    total_frames = fps * duration
    
    fig = plt.figure(figsize=(16, 9), facecolor='#0d1117')
    
    gs = GridSpec(3, 2, figure=fig, height_ratios=[4, 4, 2.5], 
                  hspace=0.18, wspace=0.12, 
                  left=0.04, right=0.96, top=0.95, bottom=0.06)
    
    ax_ol_sim = fig.add_subplot(gs[0, 0])
    ax_ol_info = fig.add_subplot(gs[0, 1])
    ax_cl_sim = fig.add_subplot(gs[1, 0])
    ax_cl_info = fig.add_subplot(gs[1, 1])
    ax_force = fig.add_subplot(gs[2, :])
    
    bg = '#0d1117'
    panel = '#161b22'
    border = '#30363d'
    red = '#f85149'
    green = '#3fb950'
    blue = '#58a6ff'
    yellow = '#d29922'
    cyan = '#39d2c0'
    white = '#e6edf3'
    gray = '#484f58'
    dim = '#21262d'
    
    for a in [ax_ol_sim, ax_ol_info, ax_cl_sim, ax_cl_info, ax_force]:
        a.set_facecolor(panel)
        for spine in a.spines.values():
            spine.set_color(border)
    
    # ===== 模拟数据 =====
    t = np.linspace(0, 1, total_frames)
    
    # 开环：抓取失败
    ol_grip = np.ones(total_frames) * 0.04
    t_close = 0.25
    t_slip = 0.40
    t_fail = 0.48
    idx_close = int(t_close * total_frames)
    idx_slip = int(t_slip * total_frames)
    idx_fail = int(t_fail * total_frames)
    
    ol_grip[idx_close:idx_close+12] = np.linspace(0.04, 0.02, 12)
    ol_grip[idx_close+12:] = 0.02
    
    ol_force = np.zeros(total_frames)
    ol_force[idx_close:idx_close+15] = np.linspace(0, 2.5, 15)
    ol_force[idx_slip:idx_slip+10] = np.linspace(2.5, 0.5, 10)
    ol_force[idx_fail:] = 0
    
    ol_slip = np.zeros(total_frames)
    ol_slip[idx_slip:idx_slip+12] = 1.0
    
    ol_obj_y = np.ones(total_frames) * 1.15
    ol_obj_y[idx_fail:idx_fail+15] = np.linspace(1.15, 0.4, 15)
    ol_obj_y[idx_fail+15:] = 0.38
    
    # 闭环：抓取成功
    cl_grip = np.ones(total_frames) * 0.04
    cl_grip[idx_close:idx_close+12] = np.linspace(0.04, 0.015, 12)
    cl_grip[idx_close+12:] = 0.015
    
    cl_force = np.zeros(total_frames)
    cl_force[idx_close:idx_close+15] = np.linspace(0, 4.0, 15)
    # 滑移检测→力补偿
    cl_slip_start = idx_slip
    cl_force[cl_slip_start:cl_slip_start+8] = np.linspace(4.0, 5.5, 8)
    cl_force[cl_slip_start+8:] = 4.8
    
    cl_slip = np.zeros(total_frames)
    cl_slip[cl_slip_start:cl_slip_start+6] = 1.0
    
    cl_obj_y = np.ones(total_frames) * 1.15
    
    cl_stiffness = np.ones(total_frames) * 200
    cl_stiffness[idx_close:idx_close+12] = np.linspace(200, 300, 12)
    cl_stiffness[idx_close+12:cl_slip_start] = 300
    cl_stiffness[cl_slip_start:cl_slip_start+8] = np.linspace(300, 350, 8)
    cl_stiffness[cl_slip_start+8:] = 300
    
    def draw_robot(ax, gripper_w, obj_y, success, title, color):
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-0.2, 2.2)
        ax.set_aspect('equal')
        ax.axis('off')
        
        # 标题
        ax.text(0, 2.1, title, ha='center', va='top', fontsize=16, 
                fontweight='bold', color=color, fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.3', facecolor=dim, edgecolor=color, linewidth=1.5))
        
        # 基座
        ax.add_patch(plt.Rectangle((-0.35, -0.15), 0.7, 0.25, 
                     facecolor='#21262d', edgecolor=gray, linewidth=1.5, zorder=2))
        
        # 臂
        arm_color = '#484f58'
        ax.plot([-0.05, -0.05], [0.1, 0.7], '-', color=arm_color, linewidth=5, solid_capstyle='round')
        ax.plot([-0.05, 0.05], [0.7, 1.2], '-', color=arm_color, linewidth=4, solid_capstyle='round')
        ax.plot([0.05, 0.05], [1.2, 1.5], '-', color=arm_color, linewidth=3, solid_capstyle='round')
        
        # 关节
        for jx, jy in [(-0.05, 0.1), (-0.05, 0.7), (0.05, 1.2), (0.05, 1.5)]:
            ax.plot(jx, jy, 'o', color=cyan, markersize=7, zorder=5)
        
        # 夹爪
        gw = gripper_w * 10
        gbase = 1.5
        glen = 0.2
        ax.plot([-gw, -gw-0.02], [gbase, gbase-glen], '-', color=yellow, linewidth=3, solid_capstyle='round')
        ax.plot([gw, gw+0.02], [gbase, gbase-glen], '-', color=yellow, linewidth=3, solid_capstyle='round')
        
        # 物体
        obj_x = 0
        ax.add_patch(plt.Rectangle((obj_x-0.08, obj_y-0.06), 0.16, 0.12,
                     facecolor=color, edgecolor=white, linewidth=1.5, alpha=0.9, zorder=3))
        
        # 抓取成功标记
        if success > 0:
            ax.text(0.35, 1.8, '✓', ha='center', va='center', fontsize=28, 
                    color=green, fontweight='bold')
        elif success < 0:
            ax.text(0.35, 1.8, '✕', ha='center', va='center', fontsize=28, 
                    color=red, fontweight='bold')
    
    def draw_info(ax, force_val, slip_val, success, stiffness=None, is_ol=False):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis('off')
        
        color = red if is_ol else green
        
        # FORCE
        ax.text(0.3, 9.2, 'FORCE', fontsize=8, color=gray, fontfamily='monospace')
        ax.barh(8.2, 8, height=0.5, color=dim, zorder=0)
        bar_w = min(force_val / 6.0 * 8, 8)
        ax.barh(8.2, bar_w, height=0.5, color=color, alpha=0.8, zorder=1)
        ax.text(0.3, 7.3, f'{force_val:.1f} N', fontsize=20, color=white, 
                fontweight='bold', fontfamily='monospace')
        
        # SLIP
        ax.text(0.3, 6.0, 'SLIP', fontsize=8, color=gray, fontfamily='monospace')
        if slip_val > 0.5:
            ax.text(0.3, 4.8, '⚠ DETECTED', fontsize=13, color=yellow, fontweight='bold', fontfamily='monospace')
            ax.add_patch(plt.Rectangle((0.2, 4.5), 2.5, 0.5, fill=False, 
                         edgecolor=yellow, linewidth=1.5, linestyle='--'))
        else:
            ax.text(0.3, 4.8, '✓ STABLE', fontsize=13, color=green, fontweight='bold', fontfamily='monospace')
        
        # STIFFNESS (only for closed-loop)
        if stiffness is not None:
            ax.text(5.5, 9.2, 'K (STIFFNESS)', fontsize=8, color=gray, fontfamily='monospace')
            ax.text(5.5, 7.8, f'{stiffness:.0f}', fontsize=22, color=blue, fontweight='bold', fontfamily='monospace')
            # 刚度条
            k_norm = (stiffness - 100) / 300
            ax.barh(7.2, k_norm * 4, height=0.4, color=blue, alpha=0.6)
            ax.barh(7.2, 4, height=0.4, color=dim, zorder=0)
        
        # STATUS
        y_pos = 3.0 if stiffness is None else 3.0
        ax.text(0.3, y_pos, 'STATUS', fontsize=8, color=gray, fontfamily='monospace')
        if success > 0:
            ax.text(0.3, y_pos - 1.2, 'GRASP OK', fontsize=15, color=green, fontweight='bold', fontfamily='monospace')
        elif success < 0:
            ax.text(0.3, y_pos - 1.2, 'FAILED', fontsize=15, color=red, fontweight='bold', fontfamily='monospace')
        else:
            ax.text(0.3, y_pos - 1.2, 'EXECUTING', fontsize=15, color=yellow, fontweight='bold', fontfamily='monospace')
    
    def draw_force_curve(ax, frame_idx):
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.3, 6.5)
        ax.set_xlabel('TIME', fontsize=9, color=gray, fontfamily='monospace')
        ax.set_ylabel('FORCE (N)', fontsize=9, color=gray, fontfamily='monospace')
        ax.tick_params(colors=gray, labelsize=8)
        ax.grid(True, alpha=0.1, color=gray)
        
        # 开环
        ax.plot(t[:frame_idx], ol_force[:frame_idx], '-', color=red, 
                linewidth=2.5, label='OPEN-LOOP', alpha=0.85)
        # 闭环
        ax.plot(t[:frame_idx], cl_force[:frame_idx], '-', color=green,
                linewidth=2.5, label='CLOSED-LOOP', alpha=0.85)
        
        # 滑移区间标记
        for i in range(min(frame_idx, total_frames)):
            if ol_slip[i] > 0.5:
                ax.axvspan(t[i]-0.003, t[i]+0.003, color=red, alpha=0.12)
            if cl_slip[i] > 0.5:
                ax.axvspan(t[i]-0.003, t[i]+0.003, color=yellow, alpha=0.15)
        
        # 图例
        legend = ax.legend(loc='upper left', fontsize=10, facecolor=panel, 
                          edgecolor=border, labelcolor=white)
        
        ax.set_title('REAL-TIME FORCE FEEDBACK', fontsize=12, color=white, 
                     fontweight='bold', fontfamily='monospace', pad=8)
        
        # 滑移标注
        slip_idx = int(0.40 * total_frames)
        if frame_idx > slip_idx + 5:
            ax.annotate('SLIP → FORCE ↑', 
                       xy=(t[slip_idx+5], cl_force[slip_idx+5]),
                       xytext=(t[slip_idx+5]+0.12, cl_force[slip_idx+5]+0.8),
                       fontsize=9, color=yellow, fontfamily='monospace',
                       arrowprops=dict(arrowstyle='->', color=yellow, lw=1.5))
    
    # ===== 生成帧 =====
    print(f"Generating {total_frames} frames...")
    
    # 进度条位置
    progress_y = 0.005
    
    for frame in range(total_frames):
        if frame % fps == 0:
            print(f"  {frame//fps}s / {duration}s ({100*frame//total_frames}%)")
        
        for a in [ax_ol_sim, ax_ol_info, ax_cl_sim, ax_cl_info, ax_force]:
            a.clear()
            a.set_facecolor(panel)
            for spine in a.spines.values():
                spine.set_color(border)
        
        # 判断状态
        ol_success = -1 if frame >= idx_fail else (1 if frame >= idx_close + 15 else 0)
        cl_success = 1 if frame >= idx_close + 20 else (0 if frame >= idx_close else 0)
        
        # 绘制
        draw_robot(ax_ol_sim, ol_grip[frame], ol_obj_y[frame], ol_success, 
                   'OPEN-LOOP', red)
        draw_info(ax_ol_info, ol_force[frame], ol_slip[frame], ol_success, is_ol=True)
        
        draw_robot(ax_cl_sim, cl_grip[frame], cl_obj_y[frame], cl_success,
                   'CLOSED-LOOP', green)
        draw_info(ax_cl_info, cl_force[frame], cl_slip[frame], cl_success, 
                  cl_stiffness[frame], is_ol=False)
        
        draw_force_curve(ax_force, frame)
        
        # 标题
        fig.suptitle('FRANKA PANDA — OPEN vs CLOSED-LOOP COMPARISON', 
                     fontsize=18, color=white, fontweight='bold', 
                     fontfamily='monospace', y=0.99)
        
        plt.savefig(f'/tmp/v3_{frame:04d}.png', dpi=100, facecolor=bg,
                   bbox_inches='tight', pad_inches=0.08)
    
    # 检查帧
    frame_count = len([f for f in os.listdir('/tmp') if f.startswith('v3_') and f.endswith('.png')])
    print(f"Generated {frame_count} frames")
    
    if frame_count == 0:
        print("ERROR: No frames generated!")
        return
    
    print("Encoding video...")
    ret = os.system(f'ffmpeg -y -r {fps} -i /tmp/v3_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 20 -preset fast /tmp/franka_v3.mp4 2>&1 | tail -5')
    print(f"ffmpeg return: {ret}")
    
    out = '/tmp/franka_v3.mp4'
    if os.path.exists(out) and os.path.getsize(out) > 1000:
        sz = os.path.getsize(out)
        print(f"Done! {out} ({sz/1024:.0f}KB)")
        
        # 清理帧
        for f in range(total_frames):
            try: os.remove(f'/tmp/v3_{f:04d}.png')
            except: pass
    else:
        print("Video generation failed!")
        # 不清理帧以便调试

if __name__ == '__main__':
    record_v3()

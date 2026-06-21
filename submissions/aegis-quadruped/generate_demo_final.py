#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aegis四足机器人 - 最终演示视频
英文在上，中文在下，不重叠
"""
import numpy as np
import mujoco
import cv2
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from aegis_zmp import AegisZMPController

# 15个核心任务
TASKS = [
    ("T1:  ZMP Stable Standing",       "ZMP稳定站立"),
    ("T2:  Dynamic Crouch",            "动态蹲起"),
    ("T3:  ZMP Balance Challenge",     "ZMP平衡挑战"),
    ("T4:  Optimized Gait Walk",       "优化步态行走"),
    ("T5:  Obstacle Navigation",       "障碍物导航"),
    ("T6:  Turn in Place",             "原地转向"),
    ("T7:  Weight Transfer",           "重心转移"),
    ("T8:  Backward Walk",             "后退行走"),
    ("T9:  Side Step",                 "侧向移动"),
    ("T10: Knee Push-up",              "膝部俯卧撑"),
    ("T11: Gait Transition",           "步态切换"),
    ("T12: Pivot Turn",                "枢轴转向"),
    ("T13: Obstacle Crossing",         "障碍物穿越"),
    ("T14: Lateral Precision",         "侧向精确移动"),
    ("T15: Complex Movement Sequence", "复合动作序列"),
]

# 中文字体
CN_FONT = None
for fp in ['/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
           '/usr/share/fonts/wqy-zenhei/wqy-zenhei.ttc',
           '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc']:
    if os.path.exists(fp):
        CN_FONT = fp
        break


def put_cn(img, text, pos, scale=0.5, color=(255,255,255)):
    """渲染中文"""
    if CN_FONT:
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.truetype(CN_FONT, int(scale * 40))
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        draw.text(pos, text, font=font, fill=(color[2], color[1], color[0]))
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    else:
        cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        return img


def overlay_text(frame, en_text, cn_text, idx, total):
    """叠加文字：英文在上，中文在下"""
    h, w = frame.shape[:2]
    
    # ===== 左上角任务信息 =====
    ov = frame.copy()
    cv2.rectangle(ov, (10, 10), (520, 120), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.7, frame, 0.3, 0, frame)
    
    # 英文任务名（绿色）
    cv2.putText(frame, en_text, (20, 42),
               cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA)
    # 中文任务名（白色，英文下方）
    frame = put_cn(frame, cn_text, (20, 72), scale=0.5, color=(220, 220, 220))
    # 技术参数
    cv2.putText(frame, "12-DOF | ZMP + PD Control", (20, 100),
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
    
    # ===== 右上角项目名 =====
    ov2 = frame.copy()
    cv2.rectangle(ov2, (w-320, 10), (w-10, 65), (0, 0, 0), -1)
    cv2.addWeighted(ov2, 0.7, frame, 0.3, 0, frame)
    cv2.putText(frame, "Aegis Quadruped Robot", (w-310, 32),
               cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, "Robothon 2026", (w-310, 55),
               cv2.FONT_HERSHEY_SIMPLEX, 0.45, (130, 130, 130), 1, cv2.LINE_AA)
    
    # ===== 底部居中大标题 =====
    ov3 = frame.copy()
    cv2.rectangle(ov3, (0, h-75), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(ov3, 0.6, frame, 0.4, 0, frame)
    
    # 英文（底部上方）
    tw = cv2.getTextSize(en_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
    cx = w // 2
    cv2.putText(frame, en_text, (cx - tw[0]//2, h-48),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    # 中文（底部下方）
    frame = put_cn(frame, cn_text, (cx - len(cn_text)*13, h-15), scale=0.55, color=(0, 220, 255))
    
    # 任务计数
    cv2.putText(frame, f"{idx+1}/{total}", (w-70, h-20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1, cv2.LINE_AA)
    
    return frame


def main():
    print("=" * 60)
    print("Generating Aegis Quadruped Demo Video (15 tasks)")
    print("=" * 60)
    
    ctrl = AegisZMPController()
    model = ctrl.model
    data = ctrl.data
    renderer = mujoco.Renderer(model, height=720, width=1280)
    
    output = os.path.join(os.path.dirname(__file__), "demo.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output, fourcc, 25, (1280, 720))
    
    task_funcs = [
        ctrl.task1_stable_stand,
        ctrl.task2_dynamic_crouch,
        ctrl.task3_zmp_balance,
        ctrl.task4_optimized_walk,
        ctrl.task5_obstacle_navigation,
        ctrl.task6_turn_in_place,
        ctrl.task7_weight_transfer,
        ctrl.task8_backward_walk,
        ctrl.task9_side_step,
        ctrl.task10_knee_pushup,
        ctrl.task11_gait_transition,
        ctrl.task12_pivot_turn,
        ctrl.task13_obstacle_crossing,
        ctrl.task14_lateral_precision,
        ctrl.task15_complex_sequence,
    ]
    
    frames_per_task = 200  # 8秒/任务
    
    for i, ((en, cn), func) in enumerate(zip(TASKS, task_funcs)):
        print(f"  [{i+1:2d}/15] {en}")
        
        # 重置
        mujoco.mj_resetData(model, data)
        
        # 执行任务
        try:
            func()
        except Exception as e:
            print(f"         Warning: {e}")
        
        # 渲染帧
        for f in range(frames_per_task):
            renderer.update_scene(data)
            frame = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            frame = overlay_text(frame, en, cn, i, len(TASKS))
            out.write(frame)
    
    out.release()
    
    # ffmpeg转码
    tmp = output + ".tmp.mp4"
    os.system(f'ffmpeg -y -i "{output}" -c:v libx264 -crf 23 -pix_fmt yuv420p "{tmp}" 2>/dev/null')
    if os.path.exists(tmp):
        os.replace(tmp, output)
    
    # 验证
    cap = cv2.VideoCapture(output)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = total / 25
    cap.release()
    
    sz = os.path.getsize(output) / 1024 / 1024
    print(f"\n✅ 视频已保存: {output}")
    print(f"   帧数: {total} | 时长: {dur:.1f}s | 大小: {sz:.1f}MB")


if __name__ == "__main__":
    main()

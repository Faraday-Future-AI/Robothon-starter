#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
录制 v3 2D 俯视图演示视频
左面板：AI决策信息（Intent + Behavior + Q-values + Prediction）
右面板：2D俯视图（机器人 + 路径 + 障碍 + 意图颜色标记）
"""
import sys, os, math, time, subprocess, shutil
# 添加项目根目录到路径
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _project_root)

import cv2
import numpy as np
from main import PatrolSimulator

# ============ 配置 ============
W, H = 1280, 720
FPS = 30
DURATION = 25.0
DT = 0.05
TOTAL_FRAMES = int(DURATION * FPS)

# 颜色
BG_COLOR = (25, 25, 35)
PANEL_BG = (35, 35, 50)
TEXT_COLOR = (220, 220, 220)
ACCENT = (0, 200, 255)
GRID_COLOR = (50, 50, 70)
OBSTACLE_COLOR = (80, 80, 200)
WAYPOINT_COLOR = (100, 180, 100)
ROBOT_COLOR = (0, 255, 200)
PATH_COLOR = (0, 150, 100)

# 意图→颜色
INTENT_COLORS = {
    "PATROL_AREA":  (100, 200, 255),    # 浅蓝
    "INVESTIGATE":  (0, 180, 255),       # 橙
    "AVOID_DANGER": (0, 0, 255),         # 红
    "RETURN_BASE":  (200, 100, 255),     # 紫
    "RECOVER":      (0, 100, 255),       # 黄
}

BEHAVIOR_COLORS = {
    "explore":          (255, 200, 0),
    "patrol":           (100, 255, 100),
    "cautious_patrol":  (200, 200, 0),
    "obstacle_avoid":   (0, 100, 255),
    "return_to_base":   (200, 150, 255),
    "recover":          (0, 100, 200),
}

# 场地参数（归一化到像素）
MAP_ORIGIN_X = 0
MAP_ORIGIN_Y = 0
MAP_SCALE = 400  # 1m = 400px

def world_to_px(wx, wy, ox=440, oy=120):
    return int(ox + wx * MAP_SCALE), int(oy - wy * MAP_SCALE)

def draw_arrow(img, pt1, pt2, color, thickness=2):
    cv2.arrowedLine(img, pt1, pt2, color, thickness, tipLength=0.3)

def draw_rounded_rect(img, x1, y1, x2, y2, color, r=10):
    cv2.rectangle(img, (x1+r, y1), (x2-r, y2), color, -1)
    cv2.rectangle(img, (x1, y1+r), (x2, y2-r), color, -1)
    cv2.circle(img, (x1+r, y1+r), r, color, -1)
    cv2.circle(img, (x2-r, y1+r), r, color, -1)
    cv2.circle(img, (x1+r, y2-r), r, color, -1)
    cv2.circle(img, (x2-r, y2-r), r, color, -1)


def record():
    sim = PatrolSimulator(duration=DURATION, dt=DT)
    sim.policy.reset()

    out_path = "/mnt/c/Users/Admin/Desktop/robothon-robot/demo.mp4"
    tmp_path = "/tmp/v3_raw.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(tmp_path, fourcc, FPS, (W, H))

    t0 = time.time()
    for frame_idx in range(TOTAL_FRAMES):
        t = frame_idx * DT

        # --- 仿真步 ---
        context = sim.policy.observe(
            robot_pos=(sim.pos[0], sim.pos[1]),
            heading=(math.cos(sim.heading), math.sin(sim.heading)),
            line_error=sim._line_error(),
            obstacle_density=sim._obstacle_density(),
            battery_level=max(0, 1.0 - t / DURATION),
        )
        decision = sim.policy.decide(context)
        behavior = decision["behavior"]
        intent = decision["info"].get("intent", "PATROL_AREA")
        target = decision["target"]

        linear, angular = sim._navigate_to(target)
        linear *= decision["speed_factor"]
        angular *= decision["steering_gain"]
        sim._step_physics(linear, angular)

        sim.behavior_ticks[behavior.value] = \
            sim.behavior_ticks.get(behavior.value, 0) + 1
        sim.intent_ticks[intent] = sim.intent_ticks.get(intent, 0) + 1

        if frame_idx % int(FPS * DT) != 0:
            continue

        # --- 画帧 ---
        frame = np.full((H, W, 3), BG_COLOR, dtype=np.uint8)

        # == 左面板（AI决策）==
        draw_rounded_rect(frame, 15, 15, 425, H-15, PANEL_BG, 12)

        # 标题
        cv2.putText(frame, "AI DECISION STACK v3", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, ACCENT, 2)

        # Intent
        intent_color = INTENT_COLORS.get(intent, TEXT_COLOR)
        cv2.putText(frame, "INTENT:", (30, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)
        cv2.putText(frame, intent, (120, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, intent_color, 2)

        # Behavior
        beh_color = BEHAVIOR_COLORS.get(behavior.value, TEXT_COLOR)
        cv2.putText(frame, "BEHAVIOR:", (30, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)
        cv2.putText(frame, behavior.value, (140, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, beh_color, 2)

        # Speed / Steering
        sf = decision["speed_factor"]
        sg = decision["steering_gain"]
        cv2.putText(frame, f"Speed: {sf:.2f}x  Steering: {sg:.1f}x",
                    (30, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_COLOR, 1)

        # Prediction
        pred = decision["info"].get("prediction_confidence", 0)
        risk_trend = decision["info"].get("risk_trend", "stable")
        cv2.putText(frame, "PREDICTION:", (30, 215),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)
        pred_color = (0, 255, 100) if pred > 0.7 else (0, 200, 255)
        cv2.putText(frame, f"conf={pred:.2f}  risk={risk_trend}",
                    (155, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.45, pred_color, 1)

        # Q-values
        q_vals = decision["info"].get("q_values", {})
        if not q_vals:
            state = sim.policy.behavior_selector._last_state
            if state and state in sim.policy.behavior_selector._q_table:
                q_vals = sim.policy.behavior_selector._q_table[state]
        cv2.putText(frame, "Q-VALUES:", (30, 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)
        y_off = 285
        for beh_name, q_val in sorted(q_vals.items(),
                                       key=lambda x: -x[1])[:5]:
            color_bar = BEHAVIOR_COLORS.get(beh_name, TEXT_COLOR)
            bar_w = int(max(0, q_val) * 60)
            cv2.rectangle(frame, (30, y_off-10), (30+bar_w, y_off+2),
                          color_bar, -1)
            cv2.putText(frame, f"{beh_name}: {q_val:.2f}",
                        (35+bar_w, y_off),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, TEXT_COLOR, 1)
            y_off += 22

        # Temperature
        temp = sim.policy.behavior_selector.temperature
        cv2.putText(frame, f"Temperature: {temp:.3f}", (30, y_off + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, TEXT_COLOR, 1)

        # 行为分布
        y_off += 50
        cv2.putText(frame, "BEHAVIOR LOG:", (30, y_off),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_COLOR, 1)
        y_off += 20
        total_b = max(1, sum(sim.behavior_ticks.values()))
        for beh_name, cnt in sorted(sim.behavior_ticks.items(),
                                     key=lambda x: -x[1])[:6]:
            pct = cnt / total_b
            bar_w = int(pct * 250)
            color = BEHAVIOR_COLORS.get(beh_name, TEXT_COLOR)
            cv2.rectangle(frame, (30, y_off-8), (30+bar_w, y_off+6),
                          color, -1)
            cv2.putText(frame, f"{beh_name} {pct*100:.0f}%",
                        (35+bar_w, y_off+3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, TEXT_COLOR, 1)
            y_off += 20

        # 时间
        cv2.putText(frame, f"t={t:.1f}s / {DURATION:.0f}s",
                    (30, H-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, ACCENT, 1)

        # == 右面板（2D 俯视图）==
        rx, ry = 440, 15
        rw, rh = W - rx - 15, H - 30
        draw_rounded_rect(frame, rx, ry, rx+rw, ry+rh, PANEL_BG, 12)

        cv2.putText(frame, "2D MAP VIEW", (rx+15, ry+30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, ACCENT, 2)

        # 网格
        ox, oy_map = rx + 40, ry + rh - 40
        for gx in range(0, 8):
            px = ox + gx * 75
            cv2.line(frame, (px, ry+50), (px, oy_map), GRID_COLOR, 1)
        for gy in range(0, 5):
            py = ry + 50 + gy * 100
            cv2.line(frame, (ox, py), (ox + 525, py), GRID_COLOR, 1)

        # 路径
        path = sim.policy.get_path_history()
        for i in range(1, len(path)):
            p1 = world_to_px(path[i-1][0], path[i-1][1], ox, oy_map)
            p2 = world_to_px(path[i][0], path[i][1], ox, oy_map)
            # 渐变颜色
            alpha = i / max(1, len(path))
            c = (int(30*alpha), int(120*alpha + 30), int(50*alpha + 30))
            cv2.line(frame, p1, p2, c, 1)

        # Waypoints
        graph = sim.policy.route_sampler.graph
        for wp_name in graph.all_waypoints():
            wp_pos = graph.position(wp_name)
            px, py = world_to_px(wp_pos[0], wp_pos[1], ox, oy_map)
            visited = sim.policy.route_sampler.get_visit_count(wp_name)
            c = WAYPOINT_COLOR if visited > 0 else (80, 80, 120)
            cv2.circle(frame, (px, py), 6, c, -1)
            cv2.circle(frame, (px, py), 6, (180, 180, 180), 1)
            cv2.putText(frame, wp_name.replace("_", " ")[:8],
                        (px-20, py-10), cv2.FONT_HERSHEY_SIMPLEX, 0.28,
                        (160, 160, 160), 1)

        # 障碍物
        for obs in sim.obstacles:
            px, py = world_to_px(obs[0], obs[1], ox, oy_map)
            cv2.circle(frame, (px, py), 14, OBSTACLE_COLOR, -1)
            cv2.circle(frame, (px, py), 14, (120, 120, 255), 2)

        # 机器人
        rpx, rpy = world_to_px(sim.pos[0], sim.pos[1], ox, oy_map)
        intent_c = INTENT_COLORS.get(intent, ROBOT_COLOR)
        cv2.circle(frame, (rpx, rpy), 10, intent_c, -1)
        cv2.circle(frame, (rpx, rpy), 12, (255, 255, 255), 2)
        # 朝向箭头
        arrow_len = 20
        ax = rpx + int(arrow_len * math.cos(sim.heading))
        ay = rpy - int(arrow_len * math.sin(sim.heading))
        draw_arrow(frame, (rpx, rpy), (ax, ay), ROBOT_COLOR, 2)

        # 图例
        ly = ry + rh - 130
        cv2.putText(frame, "LEGEND:", (rx+rw-200, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, TEXT_COLOR, 1)
        ly += 18
        for intent_name, color in list(INTENT_COLORS.items())[:4]:
            cv2.circle(frame, (rx+rw-190, ly-4), 5, color, -1)
            cv2.putText(frame, intent_name.replace("_", " ")[:15],
                        (rx+rw-178, ly),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, TEXT_COLOR, 1)
            ly += 16

        writer.write(frame)

        if frame_idx % (FPS * 5) == 0:
            elapsed = time.time() - t0
            print(f"  frame {frame_idx:4d}/{TOTAL_FRAMES} "
                  f"t={t:.1f}s intent={intent:15s} "
                  f"beh={behavior.value:20s} "
                  f"[{elapsed:.1f}s elapsed]")

    writer.release()
    print(f"\n  Raw video: {tmp_path}")

    # 编码压缩
    print("  Encoding final video...")
    subprocess.run([
        "ffmpeg", "-y", "-i", tmp_path,
        "-c:v", "libx264", "-preset", "medium",
        "-crf", "23", "-pix_fmt", "yuv420p",
        out_path
    ], capture_output=True)

    if os.path.exists(out_path):
        sz = os.path.getsize(out_path) / 1024 / 1024
        print(f"  Final: {out_path} ({sz:.1f} MB)")
    else:
        shutil.copy2(tmp_path, out_path)
        print(f"  Copied raw to {out_path}")

    os.remove(tmp_path)
    print(f"  Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    record()

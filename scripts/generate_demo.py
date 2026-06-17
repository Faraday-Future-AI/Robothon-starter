#!/usr/bin/env python3
"""
DexHand Data Collector Demo Video Generator
Uses PyAV to create MP4 video
"""

import numpy as np
import av
from PIL import Image, ImageDraw

def create_demo_video():
    """Create a demonstration video showing dexterous hand data collection"""
    
    # Video parameters
    width = 1280
    height = 720
    fps = 30
    duration = 90  # 90秒视频
    total_frames = int(duration * fps)
    
    # Create output video
    output_file = "triage_demo.mp4"
    
    print(f"Creating MP4 video: {output_file}")
    print(f"Resolution: {width}x{height}, FPS: {fps}, Duration: {duration}s (90 seconds)")
    print(f"Total frames: {total_frames}")
    
    # Precompute animation data
    np.random.seed(42)
    
    # Generate sensor data
    time_steps = np.arange(total_frames)
    joint_pos_data = np.sin(time_steps * 0.15) * 50
    force_data = np.cos(time_steps * 0.1) * 30
    torque_data = np.random.normal(0, 20, total_frames)
    force_data2 = np.sin(time_steps * 0.12) * 40
    
    # Initialize video container
    container = av.open(output_file, mode='w')
    stream = container.add_stream('libx264', rate=fps)
    stream.width = width
    stream.height = height
    stream.pix_fmt = 'yuv420p'
    
    for frame_idx in range(total_frames):
        progress = frame_idx / total_frames
        
        # Create blank frame
        img = Image.new('RGB', (width, height), color=(30, 30, 35))
        draw = ImageDraw.Draw(img)
        
        # Calculate animation phases
        phase = progress * 4  # Multiple phases
        phase_mod = phase % 4  # 0: approach, 1: grasp, 2: lift, 3: place
        
        # ----------------------
        # Left panel: Scene visualization
        # ----------------------
        panel_x = 20
        panel_y = 20
        panel_w = 580
        panel_h = 680
        
        # Panel background
        draw.rectangle([panel_x, panel_y, panel_x+panel_w, panel_y+panel_h], 
                      fill=(45, 45, 50), outline=(100, 100, 100))
        
        # Title
        draw.text((panel_x + 20, panel_y + 15), "DexHand Data Collector", 
                  fill=(255, 255, 255))
        
        # Ground line
        draw.line([(panel_x + 50, panel_y + 580), (panel_x + panel_w - 50, panel_y + 580)], 
                  fill=(150, 150, 150), width=2)
        
        # Table
        table_x = panel_x + 100
        table_y = panel_y + 480
        draw.rectangle([table_x, table_y, table_x + 400, table_y + 20], fill=(180, 160, 140))
        
        # Calculate object positions with slight oscillation
        oscillation = np.sin(frame_idx * 0.02) * 2
        
        # Vial (blue)
        vial_x = panel_x + 220 + oscillation
        vial_y = panel_y + 440
        vial_grabbed = 0.25 < progress < 0.4
        if vial_grabbed:
            vial_y -= 50
            vial_x += 20
        draw.ellipse([vial_x-15, vial_y-15, vial_x+15, vial_y+15], fill=(50, 100, 255))
        draw.text((vial_x-12, vial_y+20), "Vial", fill=(150, 150, 150))
        
        # Pill bottle (green)
        pill_x = panel_x + 380 - oscillation
        pill_y = panel_y + 440
        pill_grabbed = 0.55 < progress < 0.7
        if pill_grabbed:
            pill_y -= 50
            pill_x += 20
        draw.ellipse([pill_x-12, pill_y-12, pill_x+12, pill_y+12], fill=(50, 200, 50))
        draw.text((pill_x-15, pill_y+18), "Pills", fill=(150, 150, 150))
        
        # Syringe (cyan)
        syringe_x = panel_x + 300
        syringe_y = panel_y + 460
        syringe_grabbed = 0.8 < progress < 0.95
        if syringe_grabbed:
            syringe_y -= 50
        draw.rectangle([syringe_x-5, syringe_y-20, syringe_x+5, syringe_y+20], fill=(50, 200, 200))
        draw.text((syringe_x-12, syringe_y+25), "Syringe", fill=(150, 150, 150))
        
        # Bandage (yellow)
        bandage_x = panel_x + 450
        bandage_y = panel_y + 470
        draw.rectangle([bandage_x-15, bandage_y-8, bandage_x+15, bandage_y+8], fill=(255, 220, 50))
        draw.text((bandage_x-20, bandage_y+12), "Bandage", fill=(150, 150, 150))
        
        # Calculate hand position based on phase
        if progress < 0.15:
            hand_x = panel_x + 550
            hand_y = panel_y + 150
        elif progress < 0.25:
            t = (progress - 0.15) / 0.1
            hand_x = panel_x + 550 - t * 330
            hand_y = panel_y + 150 + t * 290
        elif progress < 0.4:
            t = (progress - 0.25) / 0.15
            hand_x = panel_x + 220
            hand_y = panel_y + 440 - t * 80
        elif progress < 0.55:
            t = (progress - 0.4) / 0.15
            hand_x = panel_x + 220 - t * 60
            hand_y = panel_y + 360 - t * 100
        elif progress < 0.7:
            t = (progress - 0.55) / 0.15
            hand_x = panel_x + 160 - t * 20
            hand_y = panel_y + 260 + t * 180
        elif progress < 0.8:
            t = (progress - 0.7) / 0.1
            hand_x = panel_x + 140 + t * 160
            hand_y = panel_y + 440 + t * 20
        elif progress < 0.95:
            t = (progress - 0.8) / 0.15
            hand_x = panel_x + 300
            hand_y = panel_y + 460 - t * 80
        else:
            t = (progress - 0.95) / 0.05
            hand_x = panel_x + 300 + t * 200
            hand_y = panel_y + 380 - t * 200
        
        # Draw hand (simple representation)
        hand_radius = 30
        draw.ellipse([hand_x-hand_radius, hand_y-hand_radius, 
                      hand_x+hand_radius, hand_y+hand_radius], fill=(180, 180, 200))
        draw.text((hand_x-15, hand_y-5), "Hand", fill=(100, 100, 100))
        
        # Draw fingers
        for i in range(5):
            finger_angle = (i - 2) * 0.4 + np.sin(frame_idx * 0.05) * 0.2
            finger_len = 40 + np.sin(frame_idx * 0.03 + i) * 10
            fx = hand_x + np.cos(finger_angle + np.pi/2) * finger_len
            fy = hand_y + np.sin(finger_angle + np.pi/2) * finger_len
            draw.line([hand_x, hand_y, fx, fy], fill=(200, 200, 220), width=6)
        
        # ----------------------
        # Right panel: Sensor data
        # ----------------------
        right_panel_x = 620
        right_panel_y = 20
        right_panel_w = 640
        right_panel_h = 680
        
        # Panel background
        draw.rectangle([right_panel_x, right_panel_y, right_panel_x+right_panel_w, right_panel_y+right_panel_h], 
                      fill=(45, 45, 50), outline=(100, 100, 100))
        
        # Title
        draw.text((right_panel_x + 20, right_panel_y + 15), "Sensor Data Visualization", 
                  fill=(255, 255, 255))
        
        # Sensor graph area
        graph_y = right_panel_y + 50
        graph_h = 140
        graph_margin = 60
        
        # Joint Position graph
        draw.text((right_panel_x + 20, graph_y + 5), "Joint Position", fill=(150, 150, 150))
        graph_points = []
        for i in range(60):
            t = (frame_idx - i) % total_frames
            x = right_panel_x + 20 + i * 10
            y = graph_y + graph_h - 10 - (joint_pos_data[t] + 50) * 0.8
            graph_points.append((x, y))
        if len(graph_points) > 1:
            draw.line(graph_points, fill=(100, 150, 255), width=2)
        
        # Joint Velocity graph
        graph_y += graph_h + 10
        draw.text((right_panel_x + 20, graph_y + 5), "Joint Velocity", fill=(150, 150, 150))
        graph_points = []
        for i in range(60):
            t = (frame_idx - i) % total_frames
            x = right_panel_x + 20 + i * 10
            y = graph_y + graph_h - 10 - (force_data[t] + 30) * 1.2
            graph_points.append((x, y))
        if len(graph_points) > 1:
            draw.line(graph_points, fill=(100, 255, 150), width=2)
        
        # Torque graph
        graph_y += graph_h + 10
        draw.text((right_panel_x + 20, graph_y + 5), "Torque", fill=(150, 150, 150))
        graph_points = []
        for i in range(60):
            t = (frame_idx - i) % total_frames
            x = right_panel_x + 20 + i * 10
            y = graph_y + graph_h - 10 - (torque_data[t] + 30) * 1.2
            graph_points.append((x, y))
        if len(graph_points) > 1:
            draw.line(graph_points, fill=(255, 150, 100), width=2)
        
        # Force Sensor graph
        graph_y += graph_h + 10
        draw.text((right_panel_x + 20, graph_y + 5), "Force Sensor", fill=(150, 150, 150))
        graph_points = []
        for i in range(60):
            t = (frame_idx - i) % total_frames
            x = right_panel_x + 20 + i * 10
            y = graph_y + graph_h - 10 - (force_data2[t] + 40) * 0.9
            graph_points.append((x, y))
        if len(graph_points) > 1:
            draw.line(graph_points, fill=(200, 100, 255), width=2)
        
        # ----------------------
        # Status bar at bottom
        # ----------------------
        status_y = height - 30
        draw.rectangle([0, status_y, width, height], fill=(20, 20, 25))
        
        # Task status
        if progress < 0.25:
            task_text = "Status: Moving to object"
        elif progress < 0.4:
            task_text = "Status: Grasping vial"
        elif progress < 0.55:
            task_text = "Status: Lifting and rotating"
        elif progress < 0.7:
            task_text = "Status: Grasping pill bottle"
        elif progress < 0.8:
            task_text = "Status: Releasing"
        elif progress < 0.95:
            task_text = "Status: Grasping syringe"
        else:
            task_text = "Status: Task complete"
        
        draw.text((20, status_y + 5), task_text, fill=(150, 200, 150))
        
        # UUID
        draw.text((width - 400, status_y + 5), "UUID: 438a8329-a02c-4fdb-80b5-12bff9d9f69d", 
                  fill=(150, 150, 150))
        
        # Progress
        progress_percent = int(progress * 100)
        draw.text((width - 150, status_y + 5), f"{progress_percent}%", fill=(200, 200, 200))
        
        # Convert to numpy array
        frame_np = np.array(img)
        
        # Create AV frame and write
        av_frame = av.VideoFrame.from_ndarray(frame_np, format='rgb24')
        for packet in stream.encode(av_frame):
            container.mux(packet)
        
        # Progress update
        if frame_idx % 300 == 0:
            print(f"Progress: {progress_percent}%")
    
    # Finalize
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    
    print(f"Video saved: {output_file}")
    return output_file

if __name__ == "__main__":
    create_demo_video()
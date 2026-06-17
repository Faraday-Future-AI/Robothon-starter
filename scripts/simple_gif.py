#!/usr/bin/env python3
"""
Simple Demo GIF Generator - Low memory version
"""

import numpy as np
from PIL import Image, ImageDraw

def create_simple_gif():
    # Reduced parameters for memory efficiency
    width = 640
    height = 360
    fps = 10
    duration = 60  # 60秒
    total_frames = int(duration * fps)
    
    output_gif = "triage_demo.gif"
    print(f"Creating GIF: {output_gif}, {width}x{height}, {fps}fps, {duration}s")
    
    np.random.seed(42)
    time_steps = np.arange(total_frames)
    joint_data = np.sin(time_steps * 0.2) * 40
    
    frames = []
    
    for frame_idx in range(total_frames):
        progress = frame_idx / total_frames
        
        img = Image.new('RGB', (width, height), color=(30, 30, 35))
        draw = ImageDraw.Draw(img)
        
        # Title
        draw.text((10, 5), "DexHand Data Collector", fill=(255, 255, 255))
        
        # Hand animation
        hand_x = 100 + int(progress * 400)
        hand_y = 150
        draw.ellipse([hand_x-20, hand_y-20, hand_x+20, hand_y+20], fill=(180, 180, 200))
        
        # Object targets
        obj_positions = [150, 250, 350, 450]
        colors = [(50, 100, 255), (50, 200, 50), (50, 200, 200), (255, 220, 50)]
        labels = ["Vial", "Pills", "Syringe", "Tool"]
        
        for i, (x, color, label) in enumerate(zip(obj_positions, colors, labels)):
            draw.ellipse([x-10, 280-10, x+10, 280+10], fill=color)
            draw.text((x-15, 295), label, fill=(150, 150, 150))
        
        # Sensor graph
        graph_points = []
        for i in range(40):
            t = (frame_idx - i) % total_frames
            gx = 50 + i * 13
            gy = 320 - (joint_data[t] + 40) * 0.5
            graph_points.append((gx, gy))
        if len(graph_points) > 1:
            draw.line(graph_points, fill=(100, 150, 255), width=2)
        
        # Status bar
        if progress < 0.25:
            status = "Moving..."
        elif progress < 0.5:
            status = "Grasping..."
        elif progress < 0.75:
            status = "Manipulating..."
        else:
            status = "Complete!"
        
        draw.text((10, height-20), f"Status: {status} | UUID: 438a8329-a02c-4fdb-80b5-12bff9d9f69d", fill=(150, 200, 150))
        
        frames.append(img)
        
        if frame_idx % 60 == 0:
            print(f"Progress: {int(progress*100)}%")
    
    # Save in chunks to reduce memory usage
    print("Saving GIF...")
    chunk_size = 100
    for i in range(0, len(frames), chunk_size):
        chunk = frames[i:i+chunk_size]
        if i == 0:
            chunk[0].save(output_gif, save_all=True, append_images=chunk[1:], 
                         duration=int(1000/fps), loop=0)
        else:
            # Append to existing
            existing = Image.open(output_gif)
            existing_frames = []
            try:
                while True:
                    existing_frames.append(existing.copy())
                    existing.seek(len(existing_frames))
            except EOFError:
                pass
            existing_frames.extend(chunk)
            existing_frames[0].save(output_gif, save_all=True, append_images=existing_frames[1:],
                                   duration=int(1000/fps), loop=0)
    
    print(f"Video saved: {output_gif}")
    return output_gif

if __name__ == "__main__":
    create_simple_gif()
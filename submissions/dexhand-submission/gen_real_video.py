#!/usr/bin/env python3
"""Generate real MuJoCo rendered demo video"""

import numpy as np
import imageio
import os

try:
    import mujoco
    MUJOCO_VERSION = 'new'
except ImportError:
    import mujoco_py
    MUJOCO_VERSION = 'old'


def create_demo_video(output_path='triage_demo.mp4', duration=30, fps=30):
    """Generate demo video with real MuJoCo rendering"""
    width, height = 640, 480
    
    # Load model
    scene_path = os.path.join(os.getcwd(), 'assets', 'scenes', 'simple_demo.xml')
    if not os.path.exists(scene_path):
        scene_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets', 'scenes', 'simple_demo.xml')
    
    if MUJOCO_VERSION == 'new':
        model = mujoco.MjModel.from_xml_path(scene_path)
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height, width)
    else:
        model = mujoco_py.load_model_from_path(scene_path)
        sim = mujoco_py.MjSim(model)
        data = sim.data
    
    total_frames = int(duration * fps)
    frames = []
    
    # Define demo phases
    phases = [
        ('Opening Hand', 0.0, 0.15),
        ('Precision Grip', 0.15, 0.30),
        ('Power Grip', 0.30, 0.45),
        ('Cap Rotation', 0.45, 0.60),
        ('Adaptive Grasp', 0.60, 0.75),
        ('Release', 0.75, 0.90),
        ('Reset', 0.90, 1.0),
    ]
    
    print(f"Generating {total_frames} frames...")
    
    for frame_idx in range(total_frames):
        t = frame_idx / total_frames
        
        # Determine current phase
        current_phase = 'Demo'
        for name, start, end in phases:
            if start <= t < end:
                current_phase = name
                break
        
        # Control hand based on phase
        progress_in_phase = 0
        for name, start, end in phases:
            if start <= t < end:
                progress_in_phase = (t - start) / (end - start)
                break
        
        # Set actuator targets
        if 'Opening' in current_phase or 'Reset' in current_phase:
            data.ctrl[:] = 0.0
        elif 'Precision' in current_phase:
            # Pinch grip - thumb and index
            data.ctrl[:] = 0.0
            ctrl = np.zeros(model.nu)
            ctrl[0] = 0.3  # thumb abd
            ctrl[1] = 0.8  # thumb flex1
            ctrl[2] = 0.6  # thumb flex2
            ctrl[3] = -0.2  # index abd
            ctrl[4] = 0.9  # index flex1
            ctrl[5] = 0.7  # index flex2
            ctrl[6] = 0.5  # index flex3
            data.ctrl[:] = ctrl * progress_in_phase
        elif 'Power' in current_phase:
            # Full fist
            data.ctrl[:] = 0.0
            ctrl = np.zeros(model.nu)
            ctrl[0] = 0.0
            ctrl[1:3] = [0.8, 0.6]  # thumb
            ctrl[3:7] = [-0.1, 1.2, 1.0, 0.8]  # index
            ctrl[7:11] = [0.0, 1.2, 1.0, 0.8]  # middle
            ctrl[11:15] = [0.1, 1.0, 0.9, 0.7]  # ring
            ctrl[15:19] = [0.2, 0.9, 0.8, 0.6]  # pinky
            data.ctrl[:] = ctrl * progress_in_phase
        elif 'Rotation' in current_phase:
            # Twisting motion
            angle = progress_in_phase * np.pi
            data.ctrl[:] = 0.5 + 0.3 * np.sin(angle)
        elif 'Adaptive' in current_phase:
            # Gentle grasp
            data.ctrl[:] = 0.3 + 0.2 * np.sin(progress_in_phase * np.pi)
        elif 'Release' in current_phase:
            # Open from closed
            data.ctrl[:] = 0.5 * (1 - progress_in_phase)
        
        # Step simulation
        if MUJOCO_VERSION == 'new':
            mujoco.mj_step(model, data)
            renderer.update_scene(data)
            frame = renderer.render()
        else:
            sim.step()
            frame = sim.render(width, height, camera_name='main_camera')
            frame = np.flipud(frame)  # Flip for correct orientation
        
        # Add text overlay using numpy
        from PIL import Image, ImageDraw, ImageFont
        img = Image.fromarray(frame)
        draw = ImageDraw.Draw(img)
        
        # Title bar
        draw.rectangle([0, 0, width, 40], fill=(0, 0, 0, 180))
        draw.text((10, 10), f"DexHand - {current_phase}", fill=(255, 255, 255))
        
        # Progress bar
        bar_width = 200
        draw.rectangle([10, height - 30, 10 + bar_width, height - 10], outline=(255, 255, 255))
        draw.rectangle([10, height - 30, 10 + int(bar_width * t), height - 10], fill=(0, 200, 100))
        draw.text((10 + bar_width + 10, height - 30), f"{int(t*100)}%", fill=(255, 255, 255))
        
        # Info
        draw.text((width - 200, height - 30), f"24-DOF | 5-Finger", fill=(200, 200, 200))
        
        frames.append(np.array(img))
        
        if frame_idx % 30 == 0:
            print(f"Progress: {frame_idx}/{total_frames} ({100*frame_idx//total_frames}%)")
    
    # Save video
    print(f"Saving video to {output_path}...")
    writer = imageio.get_writer(output_path, fps=fps, codec='libx264', quality=8)
    for frame in frames:
        writer.append_data(frame)
    writer.close()
    
    print(f"Video saved: {output_path}")
    return output_path


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='triage_demo.mp4')
    parser.add_argument('--duration', type=float, default=30)
    parser.add_argument('--fps', type=int, default=30)
    args = parser.parse_args()
    
    create_demo_video(args.output, args.duration, args.fps)

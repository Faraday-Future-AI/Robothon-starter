#!/usr/bin/env python3
"""
DexHand - Real MuJoCo Rendered Demo Video Generator
Uses MuJoCo's native renderer to create high-quality physics simulation video
"""

import argparse
import os
import sys
import numpy as np

try:
    import mujoco
except ImportError:
    print("ERROR: MuJoCo not installed. Run: pip install mujoco")
    sys.exit(1)

try:
    import imageio
except ImportError:
    print("ERROR: imageio not installed. Run: pip install imageio")
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description='Generate real MuJoCo rendered demo video')
    parser.add_argument('--output', '-o', default='demo.mp4', help='Output video path')
    parser.add_argument('--duration', '-d', type=float, default=60.0, help='Duration in seconds')
    parser.add_argument('--fps', type=int, default=30, help='Frames per second')
    parser.add_argument('--width', type=int, default=640, help='Video width')
    parser.add_argument('--height', type=int, default=480, help='Video height')
    
    args = parser.parse_args()
    
    # Find XML file
    xml_paths = [
        'assets/robots/dexhand.xml',
        'assets/scenes/simple_demo.xml',
        'assets/scenes/demo_arena.xml',
    ]
    
    model = None
    xml_path = None
    
    for path in xml_paths:
        if os.path.exists(path):
            try:
                print(f"Loading model from {path}...")
                model = mujoco.MjModel.from_xml_path(path)
                xml_path = path
                print(f"Model loaded: {model.nq} joints, {model.nu} actuators, {model.nsensor} sensors")
                break
            except Exception as e:
                print(f"Failed to load {path}: {e}")
    
    if model is None:
        print("ERROR: No valid MuJoCo model found!")
        sys.exit(1)
    
    data = mujoco.MjData(model)
    
    # Create renderer
    print(f"Creating renderer ({args.width}x{args.height})...")
    renderer = mujoco.Renderer(model, args.height, args.width)
    
    # Set camera
    renderer.update_scene(data, camera=-1)  # Use default camera
    
    # Generate frames
    total_frames = int(args.duration * args.fps)
    frames = []
    
    print(f"Generating {total_frames} frames...")
    
    # Define motion phases
    phases = [
        ("Relaxed", 0, 5, np.zeros(model.nu)),
        ("Opening", 5, 10, np.ones(model.nu) * 0.8),
        ("Wide Spread", 10, 15, np.array([-0.5, 0.2, 0.1, -0.3, 0.1, 0.1, 0.1, -0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.3, 0.1, 0.1, 0.1] if model.nu >= 19 else np.zeros(model.nu))),
        ("Precision Pinch", 15, 22, np.array([0.5, 0.8, 0.6, 0.3, 0.7, 0.5, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] if model.nu >= 19 else np.zeros(model.nu))),
        ("Tripod Grasp", 22, 30, np.array([0.4, 0.7, 0.5, 0.3, 0.6, 0.4, 0.3, 0.3, 0.6, 0.4, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] if model.nu >= 19 else np.zeros(model.nu))),
        ("Cap Rotation", 30, 40, np.array([0.5, 0.6, 0.4, 0.3, 0.5, 0.4, 0.3, 0.5, 0.4, 0.3, 0.4, 0.3, 0.2, 0.4, 0.3, 0.2, 0.4, 0.3, 0.2] if model.nu >= 19 else np.zeros(model.nu))),
        ("Power Grasp", 40, 48, np.ones(model.nu) * 0.9),
        ("Full Closure", 48, 54, np.ones(model.nu) * 1.2),
        ("Release", 54, 58, np.zeros(model.nu)),
        ("Ready", 58, 60, np.ones(model.nu) * 0.3),
    ]
    
    for frame_idx in range(total_frames):
        t = frame_idx / args.fps
        
        # Find current phase
        current_phase = phases[0]
        next_phase = phases[1] if len(phases) > 1 else phases[0]
        
        for i in range(len(phases) - 1):
            if phases[i][1] <= t < phases[i+1][1]:
                current_phase = phases[i]
                next_phase = phases[i+1]
                break
        
        # Interpolate between poses
        phase_start = current_phase[1]
        phase_end = next_phase[1]
        phase_duration = phase_end - phase_start
        
        if phase_duration > 0:
            local_t = (t - phase_start) / phase_duration
            # Smooth interpolation
            smooth_t = 0.5 * (1 - np.cos(np.pi * local_t))
            target_ctrl = current_phase[3] * (1 - smooth_t) + next_phase[3] * smooth_t
        else:
            target_ctrl = current_phase[3]
        
        # Apply control
        data.ctrl[:] = np.clip(target_ctrl[:model.nu], -1.5, 1.5)
        
        # Step simulation (multiple steps per frame for stability)
        for _ in range(3):
            mujoco.mj_step(model, data)
        
        # Render frame
        renderer.update_scene(data)
        frame = renderer.render()
        
        frames.append(frame.copy())
        
        if frame_idx % 100 == 0:
            print(f"Progress: {frame_idx}/{total_frames} ({100*frame_idx/total_frames:.1f}%) - Phase: {current_phase[0]}")
    
    # Save video
    print(f"Saving video to {args.output}...")
    
    writer = imageio.get_writer(
        args.output,
        fps=args.fps,
        codec='libx264',
        pixelformat='yuv420p',
        quality=8,
        macro_block_size=1
    )
    
    for frame in frames:
        writer.append_data(frame)
    
    writer.close()
    
    # Verify output
    output_size = os.path.getsize(args.output)
    print(f"\n✅ Video saved: {args.output}")
    print(f"   Size: {output_size / 1024:.1f} KB")
    print(f"   Duration: {args.duration}s")
    print(f"   FPS: {args.fps}")
    print(f"   Resolution: {args.width}x{args.height}")
    print(f"   Frames: {len(frames)}")
    print(f"   Model: {xml_path}")
    print(f"   Actuators: {model.nu}")
    print(f"   Sensors: {model.nsensor}")


if __name__ == "__main__":
    main()
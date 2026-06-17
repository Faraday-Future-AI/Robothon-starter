import argparse
import os
import numpy as np
import mujoco
from src.controller import AutoGraspController

def generate_demo_video(args):
    model = mujoco.MjModel.from_xml_path(args.scene)
    data = mujoco.MjData(model)
    
    viewer = mujoco.viewer.launch_passive(model, data)
    
    controller = AutoGraspController(model, data)
    
    frames = []
    frame_count = 0
    target_frames = int(args.duration / model.opt.timestep)
    
    print(f"Generating demo video...")
    print(f"Duration: {args.duration}s, FPS: {1/model.opt.timestep}")
    
    while viewer.is_running() and frame_count < target_frames:
        controller.update()
        mujoco.mj_step(model, data)
        
        if frame_count % 2 == 0:
            frame = viewer.read_pixels()
            frames.append(frame)
        
        viewer.sync()
        frame_count += 1
        
        if frame_count % 100 == 0:
            progress = (frame_count / target_frames) * 100
            print(f"Progress: {progress:.1f}% ({frame_count}/{target_frames})")
    
    viewer.close()
    
    import imageio
    output_path = os.path.join(args.output, 'demo.mp4')
    
    print(f"Saving video to {output_path}")
    imageio.mimsave(output_path, frames, fps=30)
    
    print("Demo video generated successfully!")

def main():
    parser = argparse.ArgumentParser(description='Generate demo video for dexterous hand')
    parser.add_argument('--scene', type=str, default='assets/scenes/data_collection_arena.xml',
                        help='Path to MuJoCo scene XML')
    parser.add_argument('--output', type=str, default='.',
                        help='Output directory for video')
    parser.add_argument('--duration', type=float, default=10.0,
                        help='Duration of video in seconds')
    
    args = parser.parse_args()
    
    os.makedirs(args.output, exist_ok=True)
    
    generate_demo_video(args)

if __name__ == '__main__':
    main()
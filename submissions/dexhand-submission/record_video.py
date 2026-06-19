#!/usr/bin/env python3
"""
DexHand Data Collector - MuJoCo Demo Video Generator
Renders actual MuJoCo simulation and records to MP4 video
"""

import argparse
import os
import numpy as np

# Try to import mujoco
try:
    import mujoco
    MUJOCO_VERSION = 'new'
except ImportError:
    try:
        import mujoco_py
        MUJOCO_VERSION = 'old'
    except ImportError:
        print("ERROR: MuJoCo not installed. Run: pip install mujoco")
        exit(1)

from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg


class DexHandDemoRecorder:
    def __init__(self, scene_path: str, output_path: str = "demo_video.mp4",
                 width: int = 640, height: int = 480, fps: int = 30):
        self.scene_path = scene_path
        self.output_path = output_path
        self.width = width
        self.height = height
        self.fps = fps
        
        # Load model
        if MUJOCO_VERSION == 'new':
            self.model = mujoco.MjModel.from_xml_path(scene_path)
            self.data = mujoco.MjData(self.model)
            self.renderer = mujoco.Renderer(self.model, height, width)
        else:
            self.model = mujoco_py.load_model_from_path(scene_path)
            self.data = mujoco_py.MjSim(self.model)
            self.renderer = None
            
        # Get actuator count
        self.nu = self.model.nu
        print(f"Loaded model with {self.nu} actuators")
        
    def set_hand_pose(self, pose: str):
        """Set hand to a specific pose"""
        if pose == "open":
            targets = np.zeros(self.nu)
        elif pose == "closed":
            targets = np.ones(self.nu) * 1.2
        elif pose == "grasp":
            targets = np.array([
                0.3, 0.8, 1.0,  # thumb
                0.2, 0.9, 0.8, 0.7,  # index
                0.2, 1.0, 0.9, 0.7,  # middle
                0.2, 0.8, 0.7, 0.6,  # ring
                0.3, 0.9, 0.8, 0.6   # pinky
            ])
        elif pose == "pinch":
            targets = np.array([
                0.5, 1.0, 1.2,  # thumb
                0.4, 1.0, 0.8, 0.6,  # index
                0.0, 0.0, 0.0, 0.0,  # middle
                0.0, 0.0, 0.0, 0.0,  # ring
                0.0, 0.0, 0.0, 0.0   # pinky
            ])
        elif pose == "tripod":
            targets = np.array([
                0.4, 0.9, 1.1,  # thumb
                0.3, 1.0, 0.8, 0.6,  # index
                0.3, 1.0, 0.8, 0.6,  # middle
                0.0, 0.0, 0.0, 0.0,  # ring
                0.0, 0.0, 0.0, 0.0   # pinky
            ])
        elif pose == "cap_rotate":
            targets = np.array([
                0.5, 0.7, 0.9,  # thumb - positioned for rotation
                0.3, 0.8, 0.7, 0.5,  # index - gripping
                0.3, 0.8, 0.7, 0.5,  # middle - gripping
                0.2, 0.6, 0.5, 0.4,  # ring - supporting
                0.2, 0.6, 0.5, 0.4   # pinky - supporting
            ])
        elif pose == "wide":
            targets = np.array([
                -0.5, 0.2, 0.1,  # thumb spread
                -0.3, 0.1, 0.1, 0.1,  # index spread
                0.1, 0.1, 0.1, 0.1,  # middle
                0.3, 0.1, 0.1, 0.1,  # ring spread
                0.5, 0.1, 0.1, 0.1   # pinky spread
            ])
        elif pose == "relaxed":
            targets = np.array([
                0.1, 0.2, 0.1,  # thumb
                0.1, 0.2, 0.1, 0.1,  # index
                0.1, 0.2, 0.1, 0.1,  # middle
                0.1, 0.2, 0.1, 0.1,  # ring
                0.1, 0.2, 0.1, 0.1   # pinky
            ])
        else:
            targets = np.zeros(self.nu)
            
        targets = np.clip(targets[:self.nu], -1.5, 1.5)
        
        if MUJOCO_VERSION == 'new':
            self.data.ctrl[:] = targets
        else:
            self.data.ctrl[:] = targets
            
    def interpolate_pose(self, pose1, pose2, t):
        """Interpolate between two poses"""
        self.set_hand_pose(pose1)
        if MUJOCO_VERSION == 'new':
            pose1_arr = self.data.ctrl.copy()
        else:
            pose1_arr = self.data.ctrl.copy()
            
        self.set_hand_pose(pose2)
        if MUJOCO_VERSION == 'new':
            pose2_arr = self.data.ctrl.copy()
        else:
            pose2_arr = self.data.ctrl.copy()
            
        # Smooth interpolation using cosine
        t_smooth = 0.5 * (1 - np.cos(np.pi * t))
        interpolated = pose1_arr * (1 - t_smooth) + pose2_arr * t_smooth
        
        if MUJOCO_VERSION == 'new':
            self.data.ctrl[:] = interpolated
        else:
            self.data.ctrl[:] = interpolated

    def render_frame(self):
        """Render a single frame"""
        if MUJOCO_VERSION == 'new':
            self.renderer.update_scene(self.data, camera="main_camera")
            return self.renderer.render()
        else:
            return self.data.render(self.width, self.height, camera_name="main_camera")

    def get_sensor_data(self):
        """Get current sensor readings"""
        if MUJOCO_VERSION == 'new':
            return {
                'joint_positions': self.data.qpos.copy(),
                'joint_velocities': self.data.qvel.copy(),
                'actuator_forces': self.data.actuator_force.copy(),
                'ctrl': self.data.ctrl.copy(),
            }
        else:
            return {
                'joint_positions': self.data.qpos.copy(),
                'joint_velocities': self.data.qvel.copy(),
                'actuator_forces': self.data.ctrl.copy(),
                'ctrl': self.data.ctrl.copy(),
            }

    def record_demo(self, duration: float = 60.0):
        """Record a demo video of the hand performing various grasps"""
        total_frames = int(duration * self.fps)
        frames = []
        
        # Define phases of the demo
        phases = [
            ("relaxed", 0.0, 3.0, "Relaxed - Initial State"),
            ("open", 3.0, 6.0, "Hand Opening - Full Extension"),
            ("wide", 6.0, 9.0, "Wide Spread - Finger Abduction"),
            ("relaxed", 9.0, 12.0, "Return to Relaxed"),
            ("pinch", 12.0, 18.0, "Precision Pinch - Thumb-Index"),
            ("tripod", 18.0, 24.0, "Tripod Grasp - Thumb+Index+Middle"),
            ("open", 24.0, 27.0, "Releasing"),
            ("cap_rotate", 27.0, 33.0, "Cap Rotation - Five-Finger Coordination"),
            ("grasp", 33.0, 39.0, "Power Grasp - Cylindrical Grip"),
            ("closed", 39.0, 42.0, "Full Closure - Maximum Grip"),
            ("open", 42.0, 45.0, "Releasing Object"),
            ("cap_rotate", 45.0, 51.0, "Cap Rotation - Adaptive Force"),
            ("pinch", 51.0, 57.0, "Fine Manipulation"),
            ("relaxed", 57.0, 60.0, "Final Pose - Ready State"),
        ]
        
        print(f"Recording {duration}s demo at {self.fps}fps ({total_frames} frames)")
        
        for frame_idx in range(total_frames):
            t = frame_idx / self.fps
            
            # Find current phase and interpolate
            current_phase = phases[0]
            next_phase = phases[1]
            for i, phase in enumerate(phases[:-1]):
                if phases[i][1] <= t < phases[i+1][1]:
                    current_phase = phase
                    next_phase = phases[i+1]
                    break
                    
            # Calculate interpolation within phase
            phase_start = current_phase[1]
            phase_end = next_phase[1] if t >= current_phase[1] else current_phase[2]
            phase_duration = phase_end - phase_start
            local_t = (t - phase_start) / phase_duration if phase_duration > 0 else 0
            
            # Interpolate hand pose
            self.interpolate_pose(current_phase[0], next_phase[0], local_t)
            
            # Step simulation
            if MUJOCO_VERSION == 'new':
                mujoco.mj_step(self.model, self.data)
            else:
                self.data.step()
            
            # Render frame every few steps to save time
            if frame_idx % 2 == 0:
                rgb_array = self.render_frame()
                
                # Create overlay with info
                img = Image.fromarray(rgb_array)
                draw = ImageDraw.Draw(img)
                
                # Add info text
                phase_name = current_phase[3]
                draw.rectangle([10, 10, 400, 60], fill=(0, 0, 0, 180))
                draw.text((20, 20), f"Time: {t:.1f}s | Phase: {phase_name}", fill=(255, 255, 255))
                
                # Add sensor info
                sensor_data = self.get_sensor_data()
                info_text = f"Joints: {len(sensor_data['joint_positions'])} | Actuators: {self.nu}"
                draw.text((20, 70), info_text, fill=(200, 200, 200))
                
                frames.append(np.array(img))
                
            if frame_idx % 100 == 0:
                print(f"Progress: {frame_idx}/{total_frames} frames")
                
        # Save video using imageio
        print(f"Saving video to {self.output_path}")
        try:
            import imageio
            writer = imageio.get_writer(self.output_path, fps=self.fps, codec='libx264', pixelformat='yuv420p')
            for frame in frames:
                writer.append_data(frame)
            writer.close()
        except Exception as e:
            print(f"imageio failed: {e}")
        print(f"Video saved: {self.output_path}")
        return self.output_path


def main():
    parser = argparse.ArgumentParser(description='Record DexHand demo video')
    parser.add_argument('--scene', '-s', default='./assets/scenes/demo_arena.xml',
                       help='Path to scene XML file')
    parser.add_argument('--output', '-o', default='demo_video.mp4',
                       help='Output video path')
    parser.add_argument('--duration', '-d', type=float, default=60.0,
                       help='Video duration in seconds')
    parser.add_argument('--fps', type=int, default=30,
                       help='Frames per second')
    
    args = parser.parse_args()
    
    # Check scene file exists
    if not os.path.exists(args.scene):
        print(f"ERROR: Scene file not found: {args.scene}")
        print("Please provide a valid path to the scene XML file")
        exit(1)
    
    # Create recorder
    recorder = DexHandDemoRecorder(
        scene_path=args.scene,
        output_path=args.output,
        fps=args.fps
    )
    
    # Record demo
    output_path = recorder.record_demo(duration=args.duration)
    print(f"\nDemo video created: {output_path}")
    print(f"Duration: {args.duration}s, FPS: {args.fps}")


if __name__ == "__main__":
    main()

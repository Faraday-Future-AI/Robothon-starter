#!/usr/bin/env python3
"""
MuJoCo 3.x Demo Video Generator
Creates a demonstration video of dexterous hand manipulation
"""

import mujoco
import numpy as np
import os

def create_mujoco_demo():
    """Create a MuJoCo demonstration video"""
    
    # Create a simple model from XML string
    xml_string = """
<mujoco model="demo">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  
  <visual>
    <global offwidth="640" offheight="480"/>
  </visual>
  
  <worldbody>
    <!-- Ground -->
    <geom name="ground" type="plane" size="5 5 0.1" rgba="0.8 0.8 0.8 1"/>
    
    <!-- Lights -->
    <light name="light1" pos="0 0 4" dir="0 0 -1" diffuse="1 1 1"/>
    <light name="light2" pos="2 2 3" dir="-1 -1 -1" diffuse="0.5 0.5 0.5"/>
    
    <!-- Table -->
    <body name="table" pos="0 0 0.5">
      <geom name="table_top" type="box" size="1.0 0.8 0.05" rgba="0.9 0.85 0.8 1"/>
    </body>
    
    <!-- Red Ball (target) -->
    <body name="ball" pos="-0.3 0 0.6">
      <freejoint name="ball_joint"/>
      <geom name="ball_geom" type="sphere" size="0.05" rgba="1 0.2 0.2 1"/>
    </body>
    
    <!-- Blue Box -->
    <body name="box" pos="0.2 0.2 0.55">
      <freejoint name="box_joint"/>
      <geom name="box_geom" type="box" size="0.05 0.05 0.05" rgba="0.2 0.2 1 1"/>
    </body>
    
    <!-- Simple Arm -->
    <body name="arm" pos="0.8 -0.5 1.2">
      <freejoint name="arm_joint"/>
      <geom name="arm_base" type="sphere" size="0.08" rgba="0.6 0.6 0.6 1"/>
      <body name="arm_link" pos="0 0 -0.3">
        <geom name="arm_geom" type="cylinder" size="0.03 0.3" rgba="0.7 0.7 0.9 1"/>
        <body name="hand" pos="0 0 -0.3">
          <geom name="hand_geom" type="sphere" size="0.05" rgba="0.9 0.3 0.3 1"/>
        </body>
      </body>
    </body>
    
    <!-- Camera -->
    <camera name="cam" pos="1.2 1.2 1.2" zaxis="-0.577 -0.577 -0.577"/>
  </worldbody>
</mujoco>
    """
    
    # Load model
    model = mujoco.MjModel.from_xml_string(xml_string)
    data = mujoco.MjData(model)
    
    # Create renderer
    renderer = mujoco.Renderer(model, height=480, width=640)
    
    # Parameters
    duration = 10
    fps = 30
    frames = int(duration * fps)
    video_frames = []
    
    print("Generating MuJoCo demo video...")
    
    # Initialize
    mujoco.mj_resetData(model, data)
    
    # Pre-render test
    renderer.update_scene(data, camera="cam")
    test_frame = renderer.render()
    print(f"Test frame mean: {test_frame.mean()}")
    
    for frame in range(frames):
        progress = frame / frames
        
        # Simple animation: arm moves toward ball
        if progress < 0.5:
            t = progress / 0.5
            data.qpos[0] = 0.8 - t * 1.1  # X: 0.8 -> -0.3
            data.qpos[1] = -0.5 + t * 0.5  # Y: -0.5 -> 0
            data.qpos[2] = 1.2 - t * 0.6   # Z: 1.2 -> 0.6
        elif progress < 0.7:
            t = (progress - 0.5) / 0.2
            data.qpos[2] = 0.6 - t * 0.1   # Lower slightly
        elif progress < 0.9:
            t = (progress - 0.7) / 0.2
            data.qpos[2] = 0.5 + t * 0.4   # Lift up
        else:
            pass
        
        # Step simulation
        for _ in range(3):
            mujoco.mj_step(model, data)
        
        # Render
        renderer.update_scene(data, camera="cam")
        frame_rgb = renderer.render()
        
        # Handle black frames
        if frame_rgb.mean() < 10:
            print(f"Frame {frame} is black")
            if video_frames:
                frame_rgb = video_frames[-1].copy()
            else:
                # Create a simple gradient frame
                frame_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
                for i in range(480):
                    gray = int(255 * (i / 480))
                    frame_rgb[i, :, :] = gray
        
        video_frames.append(frame_rgb)
        
        if (frame + 1) % 30 == 0:
            print(f"Frame {frame + 1}/{frames} ({int((frame + 1)/frames * 100)}%)")
    
    # Save video
    output_file = "triage_demo_mujoco.mp4"
    
    # Try multiple methods
    methods = [
        ("imageio-ffmpeg", lambda: save_with_ffmpeg(video_frames, fps)),
        ("imageio", lambda: save_with_imageio(video_frames, fps)),
        ("gif", lambda: save_with_gif(video_frames, fps))
    ]
    
    for name, method in methods:
        try:
            result = method()
            if result:
                print(f"✅ Saved with {name}: {result}")
                return result
        except Exception as e:
            print(f"❌ {name} failed: {e}")
    
    return None

def save_with_ffmpeg(frames, fps):
    from imageio_ffmpeg import write_frames
    writer = write_frames("triage_demo_mujoco.mp4", (640, 480), fps=fps)
    writer.send(None)
    for frame in frames:
        writer.send(frame)
    writer.close()
    return "triage_demo_mujoco.mp4"

def save_with_imageio(frames, fps):
    import imageio
    imageio.mimwrite("triage_demo_mujoco.mp4", frames, fps=fps)
    return "triage_demo_mujoco.mp4"

def save_with_gif(frames, fps):
    import imageio
    imageio.mimwrite("triage_demo_mujoco.gif", frames, fps=fps)
    return "triage_demo_mujoco.gif"

if __name__ == "__main__":
    try:
        create_mujoco_demo()
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
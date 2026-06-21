import os
import numpy as np
import imageio.v3 as iio
import mujoco

class VideoRecorder:
    def __init__(self, model, renderer, fps=30):
        self.model = model
        self.renderer = renderer
        self.fps = fps
        self.frames = []
        
        # Look up camera IDs
        self.camera_ids = {
            "side_angle": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "side_angle"),
            "dramatic_low": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "dramatic_low"),
            "top_down": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "top_down")
        }
        
        # Fallback to default camera (-1) if any is missing
        for cam_name, cam_id in self.camera_ids.items():
            if cam_id < 0:
                print(f"Warning: Camera '{cam_name}' not found. Using default.")
                self.camera_ids[cam_name] = -1

    def record_frame(self, data, controller_state):
        # Choose camera based on the robot controller state for a cinematic effect
        # State machine values:
        # IDLE: 0, HOVER_PICK: 1, DESCEND_PICK: 2, CLOSE: 3, LIFT: 4, HOVER_PLACE: 5, DESCEND_PLACE: 6, OPEN: 7, LIFT_PLACE: 8, RETRACT: 9, DONE: 10
        if controller_state in [1, 2, 3]: # Approaching and picking
            cam_name = "side_angle"
        elif controller_state in [4, 5]: # Lifting and carrying
            cam_name = "dramatic_low"
        elif controller_state in [6, 7, 8]: # Placing and releasing
            cam_name = "top_down"
        else:
            cam_name = "side_angle"
            
        cam_id = self.camera_ids[cam_name]
        
        # Update scene and render frame
        self.renderer.update_scene(data, camera=cam_id)
        frame = self.renderer.render()
        
        # Append a copy of the frame
        self.frames.append(frame.copy())
        return frame

    def save_video(self, output_path):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        if not self.frames:
            print("Warning: No frames recorded, cannot save video.")
            return
            
        print(f"Saving video of {len(self.frames)} frames to {output_path}...")
        try:
            iio.imwrite(output_path, np.asarray(self.frames), fps=self.fps, codec="libx264")
            print("Video saved successfully.")
        except Exception as e:
            fallback = output_path.replace(".mp4", ".gif")
            print(f"Error saving H264 MP4: {e}. Falling back to GIF: {fallback}")
            iio.imwrite(fallback, np.asarray(self.frames), fps=self.fps)
            output_path = fallback
            
        return output_path

import os
import numpy as np
import imageio
import mujoco
import cv2

class VideoRecorder:
    def __init__(self, model, renderer, fps=30, output_path=None):
        self.model = model
        self.renderer = renderer
        self.fps = fps
        self.output_path = output_path
        self.frames = []
        self.writer = None
        
        # If output_path is provided, initialize stream writer to save memory
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            try:
                self.writer = imageio.get_writer(output_path, fps=fps, codec="libx264")
                print(f"[Streaming VideoRecorder] Initialized writer to: {output_path}")
            except Exception as e:
                print(f"[Streaming VideoRecorder] Failed to initialize ffmpeg writer: {e}. Falling back to in-memory frames.")
                self.writer = None
        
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
        
        # Return a copy of the frame for processing (do not save to self.frames here)
        return frame.copy()

    def save_frame(self, frame):
        """
        Saves a frame (writes to disk if streaming, or stores in memory if fallback).
        """
        if self.writer:
            self.writer.append_data(frame)
        else:
            self.frames.append(frame.copy())

    def add_chapter_card(self, title_text, duration_seconds=1.5):
        """
        Creates and appends a premium chapter title card to the video.
        """
        num_frames = int(duration_seconds * self.fps)
        width, height = 1280, 720
        
        # Create solid dark charcoal/blue background
        card = np.zeros((height, width, 3), dtype=np.uint8)
        card[:, :] = [18, 12, 10]  # Dark charcoal (BGR)
        
        # Add subtle decorative elements
        cv2.line(card, (200, 360), (1080, 360), (60, 60, 65), 1)
        
        f_dup = cv2.FONT_HERSHEY_DUPLEX
        f_simp = cv2.FONT_HERSHEY_SIMPLEX
        
        cv2.putText(card, "TOWER STACKER PRO", (width // 2 - 90, 330), f_simp, 0.45, (120, 120, 125), 1, cv2.LINE_AA)
        
        # Calculate text width to center it
        text_size = cv2.getTextSize(title_text.upper(), f_dup, 0.9, 1)[0]
        text_x = (width - text_size[0]) // 2
        
        cv2.putText(card, title_text.upper(), (text_x, 420), f_dup, 0.9, (255, 180, 50), 2, cv2.LINE_AA)
        
        # Append frames
        for _ in range(num_frames):
            self.save_frame(card)

    def save_video(self, output_path=None):
        if self.writer:
            self.writer.close()
            print(f"[Streaming VideoRecorder] Saved video successfully to: {self.output_path}")
            return self.output_path
            
        # Fallback to in-memory frames saving
        if not self.frames:
            print("Warning: No frames recorded, cannot save video.")
            return
            
        path = output_path or self.output_path
        if not path:
            print("Warning: No output path specified for video saving.")
            return
            
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"Saving video of {len(self.frames)} frames in-memory to {path}...")
        try:
            imageio.imwrite(path, np.asarray(self.frames), fps=self.fps, codec="libx264")
            print("Video saved successfully.")
        except Exception as e:
            fallback = path.replace(".mp4", ".gif")
            print(f"Error saving H264 MP4: {e}. Falling back to GIF: {fallback}")
            imageio.imwrite(fallback, np.asarray(self.frames), fps=self.fps)
            path = fallback
            
        return path

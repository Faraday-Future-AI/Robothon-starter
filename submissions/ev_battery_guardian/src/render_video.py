import imageio
import mujoco
import numpy as np
import os

class VideoRenderer:
    def __init__(self, model, data, fps=30, output_path="media/demo.mp4"):
        self.model = model
        self.data = data
        self.fps = fps
        self.output_path = output_path
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        
        self.renderer = mujoco.Renderer(model, 480, 640)
        self.frames = []
        self.last_render_time = -1.0
        
        self.has_cv2 = False
        self.has_pil = False
        try:
            import cv2
            self.has_cv2 = True
        except ImportError:
            try:
                from PIL import Image, ImageDraw, ImageFont
                self.has_pil = True
            except ImportError:
                pass

    def render_step(self, time, state_machine=None, success=False):
        if time - self.last_render_time >= 1.0 / self.fps:
            self.renderer.update_scene(self.data, "main_cam")
            pixels = self.renderer.render()
            
            if state_machine is not None:
                gates_passed = sum(state_machine.success_gates.values())
                total_gates = len(state_machine.success_gates)
                text_lines = [
                    "Project: EV-Battery Guardian",
                    f"State: {state_machine.state}",
                    f"Hot cell: {state_machine.hot_cell_idx}",
                    f"Gates: {gates_passed}/{total_gates}"
                ]
                if success:
                    text_lines.append("task_success = TRUE")

                if self.has_cv2:
                    import cv2
                    pixels = np.ascontiguousarray(pixels)
                    overlay = pixels.copy()
                    cv2.rectangle(overlay, (0, 0), (640, 140), (0, 0, 0), -1)
                    pixels = cv2.addWeighted(overlay, 0.5, pixels, 0.5, 0)
                    
                    y = 25
                    for i, line in enumerate(text_lines):
                        color = (0, 255, 0) if "TRUE" in line else ((255, 150, 0) if "Hot" in line else (255, 255, 255))
                        cv2.putText(pixels, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                        y += 30
                        
                elif self.has_pil:
                    from PIL import Image, ImageDraw
                    img = Image.fromarray(pixels)
                    draw = ImageDraw.Draw(img)
                    draw.rectangle(((0, 0), (640, 140)), fill=(0, 0, 0, 128))
                    y = 10
                    for line in text_lines:
                        draw.text((10, y), line, fill=(255, 255, 255))
                        y += 25
                    pixels = np.array(img)
                    
            self.frames.append(pixels.copy())
            self.last_render_time = time

    def save(self):
        if len(self.frames) > 0:
            imageio.mimsave(self.output_path, self.frames, fps=self.fps)
            print(f"Saved video to {self.output_path}")

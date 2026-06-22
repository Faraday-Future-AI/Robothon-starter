"""
3D Robot Animation Demo
Creates a MuJoCo-style animation showing dexterous manipulation
"""

import numpy as np
import imageio
from PIL import Image, ImageDraw
import math


class MujocoStyleDemo:
    """Create MuJoCo-style 3D animation."""
    
    def __init__(self, output_path="mujoco_style_demo.mp4", duration=30):
        self.output_path = output_path
        self.duration = duration
        self.fps = 30
        self.total_frames = duration * self.fps
        self.width = 1280
        self.height = 720
        
        # Camera settings
        self.camera_angle = 0
        self.camera_distance = 3.0
        self.camera_height = 1.5
        
        # Animation state
        self.frame = 0
        
    def project_3d_to_2d(self, x, y, z):
        """Project 3D coordinates to 2D screen."""
        scale = self.camera_distance / (self.camera_distance - y)
        x_proj = x * scale * 200 + self.width / 2
        z_proj = -z * scale * 200 + self.height / 2
        return int(x_proj), int(z_proj)
    
    def draw_box(self, draw, x, y, z, size_x, size_y, size_z, color):
        """Draw a 3D box."""
        corners = [
            (x - size_x/2, y - size_y/2, z - size_z/2),
            (x + size_x/2, y - size_y/2, z - size_z/2),
            (x + size_x/2, y + size_y/2, z - size_z/2),
            (x - size_x/2, y + size_y/2, z - size_z/2),
            (x - size_x/2, y - size_y/2, z + size_z/2),
            (x + size_x/2, y - size_y/2, z + size_z/2),
            (x + size_x/2, y + size_y/2, z + size_z/2),
            (x - size_x/2, y + size_y/2, z + size_z/2),
        ]
        
        projected = [self.project_3d_to_2d(c[0], c[1], c[2]) for c in corners]
        
        faces = [
            [0, 1, 2, 3],   # Back
            [4, 5, 6, 7],   # Front
            [0, 4, 7, 3],   # Left
            [1, 5, 6, 2],   # Right
            [3, 2, 6, 7],   # Top
            [0, 1, 5, 4],   # Bottom
        ]
        
        for face in faces:
            draw.polygon([projected[i] for i in face], fill=color)
    
    def draw_cylinder(self, draw, x, y, z, length, radius, color, axis='y'):
        """Draw a cylinder."""
        segments = 4
        for i in range(segments):
            angle = i * (2 * math.pi / segments)
            cx = x + math.cos(angle) * radius
            cz = z + math.sin(angle) * radius
            self.draw_box(draw, cx, y, cz, radius*0.4, length, radius*0.4, color)
    
    def draw_sphere(self, draw, x, y, z, radius, color):
        """Draw a sphere."""
        self.draw_box(draw, x, y, z, radius*1.2, radius*1.2, radius*1.2, color)
    
    def create_frame(self):
        """Create a single animation frame."""
        img = Image.new('RGB', (self.width, self.height), (10, 10, 20))
        draw = ImageDraw.Draw(img)
        
        self.camera_angle += 0.02
        progress = (self.frame / self.total_frames) % 1
        
        ground_color = (40, 40, 50)
        draw.rectangle([0, self.height//2, self.width, self.height], fill=ground_color)
        
        grid_color = (60, 60, 70)
        for i in range(-5, 6):
            x1, y1 = self.project_3d_to_2d(-5, 0, i)
            x2, y2 = self.project_3d_to_2d(5, 0, i)
            draw.line([x1, y1, x2, y2], fill=grid_color, width=1)
            
            x1, y1 = self.project_3d_to_2d(i, 0, -5)
            x2, y2 = self.project_3d_to_2d(i, 0, 5)
            draw.line([x1, y1, x2, y2], fill=grid_color, width=1)
        
        base_x = 0
        base_y = 0.3
        base_z = 0
        
        arm_extend = math.sin(progress * 2 * math.pi) * 0.5 + 0.5
        
        self.draw_box(draw, base_x, base_y, base_z, 0.3, 0.1, 0.3, (120, 120, 140))
        
        upper_arm_length = 0.8
        upper_arm_angle = -0.5 - arm_extend * 0.8
        upper_arm_x = base_x
        upper_arm_y = base_y + 0.1
        upper_arm_z = base_z + math.sin(upper_arm_angle) * upper_arm_length
        upper_arm_y_end = upper_arm_y + math.cos(upper_arm_angle) * upper_arm_length
        
        self.draw_cylinder(draw, upper_arm_x, (upper_arm_y + upper_arm_y_end)/2, upper_arm_z/2, 
                          upper_arm_length, 0.08, (100, 100, 130), axis='y')
        
        forearm_length = 0.6
        forearm_angle = 0.5 + arm_extend * 0.6
        forearm_x = upper_arm_x
        forearm_y = upper_arm_y_end
        forearm_z = upper_arm_z + math.sin(forearm_angle) * forearm_length
        forearm_y_end = forearm_y + math.cos(forearm_angle) * forearm_length
        
        self.draw_cylinder(draw, forearm_x, (forearm_y + forearm_y_end)/2, (upper_arm_z + forearm_z)/2,
                          forearm_length, 0.06, (80, 80, 110), axis='y')
        
        wrist_size = 0.12
        self.draw_sphere(draw, forearm_x, forearm_y_end, forearm_z, wrist_size, (130, 130, 150))
        
        finger_length = 0.25
        grip_progress = math.sin(progress * math.pi * 4) * 0.5 + 0.5
        
        thumb_angle = -0.5 + grip_progress * 0.8
        thumb_x = forearm_x + 0.1
        thumb_y = forearm_y_end
        thumb_z = forearm_z + math.sin(thumb_angle) * finger_length
        thumb_y_end = thumb_y + math.cos(thumb_angle) * finger_length
        self.draw_cylinder(draw, thumb_x, (thumb_y + thumb_y_end)/2, (forearm_z + thumb_z)/2,
                          finger_length, 0.03, (180, 80, 80), axis='y')
        
        index_angle = 0.3 - grip_progress * 0.6
        index_x = forearm_x - 0.08
        index_y = forearm_y_end
        index_z = forearm_z + math.sin(index_angle) * finger_length
        index_y_end = index_y + math.cos(index_angle) * finger_length
        self.draw_cylinder(draw, index_x, (index_y + index_y_end)/2, (forearm_z + index_z)/2,
                          finger_length, 0.03, (80, 80, 180), axis='y')
        
        middle_angle = 0.2 - grip_progress * 0.5
        middle_x = forearm_x
        middle_y = forearm_y_end
        middle_z = forearm_z + math.sin(middle_angle) * finger_length
        middle_y_end = middle_y + math.cos(middle_angle) * finger_length
        self.draw_cylinder(draw, middle_x, (middle_y + middle_y_end)/2, (forearm_z + middle_z)/2,
                          finger_length, 0.03, (80, 180, 120), axis='y')
        
        obj_x = 0.5 + math.sin(progress * math.pi) * 0.3
        obj_y = 0.15
        obj_z = 0.3 + math.cos(progress * math.pi) * 0.2
        
        if grip_progress > 0.8:
            obj_y += (grip_progress - 0.8) * 0.5
        
        self.draw_box(draw, obj_x, obj_y, obj_z, 0.15, 0.15, 0.15, (50, 150, 255))
        
        self.draw_box(draw, -0.4, 0.15, -0.3, 0.12, 0.12, 0.12, (50, 200, 50))
        
        self.draw_cylinder(draw, 0, 0.15, -0.5, 0.2, 0.08, (200, 50, 50), axis='z')
        
        draw.text((self.width//2, 30), "DexHand Data Collector", 
                  fill=(200, 200, 255), anchor="mm", font_size=24)
        
        bar_width = 400
        bar_height = 8
        bar_x = (self.width - bar_width) // 2
        bar_y = self.height - 50
        draw.rectangle([bar_x, bar_y, bar_x + bar_width, bar_y + bar_height], 
                       fill=(50, 50, 70), outline=(100, 100, 130))
        draw.rectangle([bar_x, bar_y, bar_x + int(bar_width * progress), bar_y + bar_height], 
                       fill=(50, 150, 255))
        
        self.frame += 1
        return img
    
    def generate(self):
        """Generate the video with streaming to avoid memory issues."""
        print(f"Generating MuJoCo-style demo video: {self.output_path}")
        print(f"Duration: {self.duration}s ({self.total_frames} frames)")
        
        writer = imageio.get_writer(self.output_path, fps=self.fps, codec='libx264', quality=8)
        
        for i in range(self.total_frames):
            frame = self.create_frame()
            writer.append_data(np.array(frame))
            
            if i % (self.fps * 5) == 0:
                progress = (i / self.total_frames) * 100
                print(f"Progress: {progress:.1f}% ({i}/{self.total_frames} frames)")
        
        writer.close()
        print(f"\n✓ Video generated successfully: {self.output_path}")


def main():
    """Main function."""
    print("="*60)
    print("  MuJoCo Style 3D Animation Demo")
    print("  DexHand Data Collector")
    print("="*60)
    
    demo = MujocoStyleDemo(output_path="mujoco_style_demo.mp4", duration=30)
    demo.generate()
    
    print("\n✓ All done!")


if __name__ == "__main__":
    main()
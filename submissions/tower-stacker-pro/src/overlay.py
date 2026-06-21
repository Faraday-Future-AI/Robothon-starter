import cv2
import numpy as np

class HUDOverlay:
    def __init__(self, width=1280, height=720):
        self.width = width
        self.height = height

    def draw(self, frame, info):
        """
        Draws a premium glassmorphic HUD overlay on the image frame.
        info dict must contain:
          - level_name: str
          - level_num: int
          - stacked: int
          - total: int
          - height_cm: float
          - status: str
          - force_n: float
        """
        # Ensure we operate on a writable copy
        frame_out = frame.copy()
        
        # 1. Draw Translucent Header Bar (Glassmorphic dark banner)
        overlay = frame_out.copy()
        # Top banner dimensions
        by1, by2 = 20, 95
        bx1, bx2 = 20, self.width - 20
        cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (18, 12, 10), -1) # Dark charcoal background
        
        # Bottom banner dimensions (for sensor readings)
        sy1, sy2 = self.height - 55, self.height - 20
        cv2.rectangle(overlay, (bx1, sy1), (bx2, sy2), (18, 12, 10), -1)
        
        # Apply alpha blend
        alpha = 0.70
        cv2.addWeighted(overlay, alpha, frame_out, 1 - alpha, 0, frame_out)
        
        # Draw borders
        cv2.rectangle(frame_out, (bx1, by1), (bx2, by2), (100, 100, 105), 1) # Thin gray border
        cv2.rectangle(frame_out, (bx1, sy1), (bx2, sy2), (100, 100, 105), 1)
        
        # Font settings
        f_dup = cv2.FONT_HERSHEY_DUPLEX
        f_simp = cv2.FONT_HERSHEY_SIMPLEX
        
        # 2. Section 1: Title
        cv2.putText(frame_out, "ROBOTHON 2026", (40, 45), f_simp, 0.4, (120, 120, 125), 1, cv2.LINE_AA)
        cv2.putText(frame_out, "TOWER STACKER PRO", (40, 75), f_dup, 0.7, (240, 240, 255), 1, cv2.LINE_AA)
        
        # Divider 1
        cv2.line(frame_out, (360, 30), (360, 85), (60, 60, 65), 1)
        
        # Section 2: Level
        level_str = f"L{info['level_num']}: {info['level_name']}"
        cv2.putText(frame_out, "CHALLENGE LEVEL", (380, 45), f_simp, 0.4, (120, 120, 125), 1, cv2.LINE_AA)
        cv2.putText(frame_out, level_str, (380, 75), f_dup, 0.6, (255, 180, 50), 1, cv2.LINE_AA) # Orange-Yellow
        
        # Divider 2
        cv2.line(frame_out, (610, 30), (610, 85), (60, 60, 65), 1)
        
        # Section 3: Cubes Stacked
        stacked_str = f"{info['stacked']} / {info['total']}"
        cv2.putText(frame_out, "STACK COUNT", (630, 45), f_simp, 0.4, (120, 120, 125), 1, cv2.LINE_AA)
        cv2.putText(frame_out, stacked_str, (630, 75), f_dup, 0.65, (50, 220, 255), 1, cv2.LINE_AA) # Cyan
        
        # Divider 3
        cv2.line(frame_out, (790, 30), (790, 85), (60, 60, 65), 1)
        
        # Section 4: Stack Height
        height_str = f"{info['height_cm']:.1f} cm"
        cv2.putText(frame_out, "TOWER HEIGHT", (810, 45), f_simp, 0.4, (120, 120, 125), 1, cv2.LINE_AA)
        cv2.putText(frame_out, height_str, (810, 75), f_dup, 0.65, (100, 255, 100), 1, cv2.LINE_AA) # Light Green
        
        # Divider 4
        cv2.line(frame_out, (970, 30), (970, 85), (60, 60, 65), 1)
        
        # Section 5: Status
        status_text = info['status'].upper()
        # Set status color dynamically
        status_color = (255, 255, 255) # White
        if "RETRY" in status_text or "FAIL" in status_text:
            status_color = (80, 120, 255) # Yellowish-Red (BGR: Orange-Red)
        elif "DONE" in status_text or "SUCCESS" in status_text:
            status_color = (0, 255, 0) # Green
        elif "PLACING" in status_text:
            status_color = (255, 150, 0) # Blue
        elif "GRASP" in status_text:
            status_color = (255, 0, 255) # Magenta
            
        cv2.putText(frame_out, "SYSTEM STATUS", (990, 45), f_simp, 0.4, (120, 120, 125), 1, cv2.LINE_AA)
        cv2.putText(frame_out, status_text, (990, 75), f_dup, 0.6, status_color, 1, cv2.LINE_AA)
        
        # 3. Bottom Banner: Sensor & Physics Info
        force_n = info['force_n']
        # Show contact force
        force_str = f"Gripper Contact Force: {force_n:.2f} N"
        cv2.putText(frame_out, force_str, (40, self.height - 35), f_simp, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
        
        # Show physics engine stats
        time_str = f"Sim Time: {info.get('sim_time', 0.0):.2f}s"
        cv2.putText(frame_out, time_str, (self.width - 200, self.height - 35), f_simp, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        
        # Optionally draw perturbation alerts in bottom center
        pert = info.get('perturbation_alert')
        if pert:
            cv2.putText(frame_out, pert, (self.width // 2 - 150, self.height - 35), f_simp, 0.45, (80, 80, 255), 1, cv2.LINE_AA) # Red text
            
        return frame_out

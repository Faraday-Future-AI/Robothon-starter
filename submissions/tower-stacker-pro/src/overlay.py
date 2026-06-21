import cv2
import numpy as np

class HUDOverlay:
    def __init__(self, width=1280, height=720):
        self.width = width
        self.height = height
        self.ee_trace = []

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
            
        # 4. Premium Presentation Upgrade: Tactile Heatmap & Cartesian Trace overlay
        # Append current EE position to history
        if "ee_pos" in info:
            self.ee_trace.append(info["ee_pos"])
            if len(self.ee_trace) > 500:
                self.ee_trace.pop(0)
                
        # Draw Glassmorphic backgrounds for overlays
        overlay_map = frame_out.copy()
        
        # Tactile Map Box
        tx1, ty1 = self.width - 240, 110
        tx2, ty2 = self.width - 20, 290
        cv2.rectangle(overlay_map, (tx1, ty1), (tx2, ty2), (18, 12, 10), -1)
        
        # Cartesian Trace Box
        mx1, my1 = self.width - 240, 310
        mx2, my2 = self.width - 20, 520
        cv2.rectangle(overlay_map, (mx1, my1), (mx2, my2), (18, 12, 10), -1)
        
        # Apply translucent blending
        cv2.addWeighted(overlay_map, 0.70, frame_out, 0.30, 0, frame_out)
        
        # Draw container borders
        cv2.rectangle(frame_out, (tx1, ty1), (tx2, ty2), (100, 100, 105), 1)
        cv2.rectangle(frame_out, (mx1, my1), (mx2, my2), (100, 100, 105), 1)
        
        # --- DRAW TACTILE MAP ---
        cv2.putText(frame_out, "GRIP TACTILE PRESSURE MAP", (tx1 + 15, ty1 + 25), f_simp, 0.38, (120, 120, 125), 1, cv2.LINE_AA)
        
        # Retrieve 8 touch readings from info (if available)
        touch_vals = info.get("tactile_readings", [0.0] * 8)
        
        # Define Left & Right finger drawing positions
        # Left finger starts at (tx1 + 45, ty1 + 50)
        # Right finger starts at (tx1 + 135, ty1 + 50)
        cell_w, cell_h = 25, 35
        
        # Helper to draw a finger grid
        # layout: 2 columns, 2 rows
        # readings format: [bot_l, top_l, bot_r, top_r]
        def draw_finger_grid(start_x, start_y, readings):
            # Column 1 (left side of finger pad)
            # Row 1 (top): readings[1]
            # Row 2 (bottom): readings[0]
            # Column 2 (right side of finger pad)
            # Row 1 (top): readings[3]
            # Row 2 (bottom): readings[2]
            cells = [
                ((start_x, start_y), (start_x + cell_w, start_y + cell_h), readings[1]), # top left
                ((start_x, start_y + cell_h), (start_x + cell_w, start_y + 2 * cell_h), readings[0]), # bottom left
                ((start_x + cell_w, start_y), (start_x + 2 * cell_w, start_y + cell_h), readings[3]), # top right
                ((start_x + cell_w, start_y + cell_h), (start_x + 2 * cell_w, start_y + 2 * cell_h), readings[2]), # bottom right
            ]
            for pt1, pt2, val in cells:
                p = min(1.0, val / 1.5)
                # Modern BGR heatmap: green (50,220,50) to red (50,20,255)
                color = (int(50 * (1-p) + 20 * p), int(220 * (1-p) + 20 * p), int(50 * (1-p) + 255 * p))
                cv2.rectangle(frame_out, pt1, pt2, color, -1)
                cv2.rectangle(frame_out, pt1, pt2, (100, 100, 105), 1)

        draw_finger_grid(tx1 + 45, ty1 + 50, touch_vals[0:4])
        draw_finger_grid(tx1 + 145, ty1 + 50, touch_vals[4:8])
        
        cv2.putText(frame_out, "L FINGER", (tx1 + 45, ty1 + 140), f_simp, 0.35, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(frame_out, "R FINGER", (tx1 + 145, ty1 + 140), f_simp, 0.35, (200, 200, 200), 1, cv2.LINE_AA)
        
        # --- DRAW CARTESIAN TRACE MINI-MAP ---
        cv2.putText(frame_out, "EE CARTESIAN TRACE (X-Y)", (mx1 + 15, my1 + 25), f_simp, 0.38, (120, 120, 125), 1, cv2.LINE_AA)
        
        cx = mx1 + 110
        cy = my1 + 120
        scale = 220.0 # pixels per meter (workspace +- 0.35m fits nicely)
        
        # Draw platform boundary (0.08x0.08m)
        plat_sz = int(0.04 * scale)
        cv2.rectangle(frame_out, (cx - plat_sz, cy - plat_sz), (cx + plat_sz, cy + plat_sz), (100, 255, 100), 1)
        cv2.putText(frame_out, "PLATFORM", (cx - plat_sz, cy + plat_sz + 12), f_simp, 0.3, (100, 255, 100), 1, cv2.LINE_AA)
        
        # Draw spawn area boundary
        # x_min=0.45, x_max=0.62, y_min=-0.28, y_max=0.28
        # Map center is robot x=0.55, y=0.0
        # Horizontal: x_px = cx - int(y_robot * scale)
        # Vertical: y_px = cy - int((x_robot - 0.55) * scale)
        sy_min_px = cx - int(0.28 * scale)
        sy_max_px = cx - int(-0.28 * scale)
        sx_min_px = cy - int((0.62 - 0.55) * scale)
        sx_max_px = cy - int((0.45 - 0.55) * scale)
        cv2.rectangle(frame_out, (sy_min_px, sx_min_px), (sy_max_px, sx_max_px), (60, 60, 65), 1, cv2.LINE_4)
        
        # Draw past trace line
        if len(self.ee_trace) > 1:
            px_points = []
            for x, y, z in self.ee_trace:
                px = cx - int(y * scale)
                py = cy - int((x - 0.55) * scale)
                px_points.append([px, py])
            pts = np.array(px_points, dtype=np.int32)
            cv2.polylines(frame_out, [pts], False, (255, 255, 50), 1, cv2.LINE_AA) # Glowing Cyan line
            
        # Draw current position marker
        if "ee_pos" in info:
            ex, ey, ez = info["ee_pos"]
            curr_x = cx - int(ey * scale)
            curr_y = cy - int((ex - 0.55) * scale)
            cv2.circle(frame_out, (curr_x, curr_y), 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame_out, (curr_x, curr_y), 5, (255, 255, 50), 1, cv2.LINE_AA)
            
        return frame_out

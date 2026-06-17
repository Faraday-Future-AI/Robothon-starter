#!/usr/bin/env python3
"""
Simple demo video generator for FFAI Robothon
Creates a demonstration video without requiring full MuJoCo rendering
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle, Rectangle
import os

def create_hand_demo():
    """Create a simple demonstration of dexterous hand manipulation"""
    
    # Setup figure
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_xlim(-0.3, 0.3)
    ax.set_ylim(-0.2, 0.4)
    ax.set_aspect('equal')
    ax.set_title('Dexterous Hand Triage Demo - Medical Vial Grasping', fontsize=14, fontweight='bold')
    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.grid(True, alpha=0.3)
    
    # Draw table
    table = Rectangle((-0.25, -0.15), 0.5, 0.05, color='#8B4513', alpha=0.7, label='Work Table')
    ax.add_patch(table)
    
    # Draw medical vial
    vial = Circle((0, 0), 0.03, color='#4169E1', alpha=0.8, label='Medical Vial')
    ax.add_patch(vial)
    
    # Draw hand palm
    palm = Circle((0, 0.15), 0.05, color='#FF6B6B', alpha=0.9, label='Hand Palm')
    ax.add_patch(palm)
    
    # Draw fingers (5 fingers)
    fingers = []
    finger_colors = ['#FF9999', '#FFB3B3', '#FFCCCC', '#FFE6E6', '#FFF0F0']
    finger_angles = np.linspace(-np.pi/3, np.pi/3, 5)
    
    for i, (angle, color) in enumerate(zip(finger_angles, finger_colors)):
        # Finger base
        base_x = 0.15 + 0.02 * np.cos(angle)
        base_y = 0.15 + 0.02 * np.sin(angle)
        
        # Finger segments
        finger = Circle((base_x, base_y), 0.015, color=color, alpha=0.9)
        ax.add_patch(finger)
        fingers.append(finger)
    
    # Add legend
    ax.legend(loc='upper right', fontsize=10)
    
    # Add text annotations
    status_text = ax.text(-0.28, 0.35, 'Status: Initializing...', fontsize=12, 
                         bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    
    # Animation frames
    frames = 200
    
    def animate(frame):
        # Phase 1: Approach (frames 0-50)
        if frame < 50:
            progress = frame / 50
            palm.center = (0, 0.15 - 0.1 * progress)
            status_text.set_text(f'Status: Approaching vial... ({int(progress*100)}%)')
            
        # Phase 2: Grasp (frames 50-100)
        elif frame < 100:
            progress = (frame - 50) / 50
            # Move fingers toward vial
            for i, finger in enumerate(fingers):
                angle = finger_angles[i]
                target_x = 0.03 * np.cos(angle)
                target_y = 0.03 * np.sin(angle)
                start_x = 0.15 + 0.02 * np.cos(angle)
                start_y = 0.15 + 0.02 * np.sin(angle)
                finger.center = (start_x + (target_x - start_x) * progress,
                               start_y + (target_y - start_y) * progress)
            status_text.set_text(f'Status: Grasping vial... ({int(progress*100)}%)')
            
        # Phase 3: Lift (frames 100-150)
        elif frame < 150:
            progress = (frame - 100) / 50
            # Lift hand and vial
            palm.center = (0, 0.05 + 0.15 * progress)
            vial.center = (0, 0 + 0.15 * progress)
            for finger in fingers:
                finger.center = (finger.center[0], finger.center[1] + 0.15 * progress)
            status_text.set_text(f'Status: Lifting vial... ({int(progress*100)}%)')
            
        # Phase 4: Rotate cap (frames 150-200)
        else:
            progress = (frame - 150) / 50
            # Simulate rotation by changing finger positions
            for i, finger in enumerate(fingers):
                angle = finger_angles[i] + progress * np.pi/2
                radius = 0.03
                finger.center = (radius * np.cos(angle) + palm.center[0],
                               radius * np.sin(angle) + palm.center[1])
            status_text.set_text(f'Status: Rotating cap... ({int(progress*100)}%)')
        
        return [palm, vial, status_text] + fingers
    
    # Create animation
    anim = animation.FuncAnimation(fig, animate, frames=frames, interval=50, blit=True)
    
    # Save as GIF (doesn't require ffmpeg)
    output_file = 'triage_demo.gif'
    print(f"Generating demo video: {output_file}")
    anim.save(output_file, writer='pillow', fps=20)
    print(f"Demo video saved: {output_file}")
    
    plt.close()
    return output_file

if __name__ == '__main__':
    try:
        output = create_hand_demo()
        print(f"\n✅ Demo video generated successfully: {output}")
        print(f"File size: {os.path.getsize(output) / (1024*1024):.2f} MB")
        print("Note: Generated as GIF format. For MP4, install ffmpeg.")
    except Exception as e:
        print(f"❌ Error generating demo video: {e}")
        print("Note: This is a simplified demo. Full simulation requires MuJoCo environment.")
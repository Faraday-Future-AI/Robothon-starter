#!/usr/bin/env python3
"""
Keyboard Teleoperation for Dexterous Hand
Controls:
  Space - Close grip
  Shift - Open grip
  i/I - Index finger up/down
  m/M - Middle finger up/down
  r/R - Ring finger up/down
  p/P - Pinky finger up/down
  t/T - Thumb up/down
  q - Quit
"""

import numpy as np
import sys

try:
    import mujoco
    MUJOCO_VERSION = 'new'
except ImportError:
    import mujoco_py
    MUJOCO_VERSION = 'old'

from robot_controller import TeleoperationController


def run_teleop(scene_path='assets/scenes/demo_arena.xml'):
    """Run keyboard teleoperation"""
    # Load model
    if MUJOCO_VERSION == 'new':
        model = mujoco.MjModel.from_xml_path(scene_path)
        data = mujoco.MjData(model)
        viewer = mujoco.viewer.launch_passive(model, data)
    else:
        model = mujoco_py.load_model_from_path(scene_path)
        sim = mujoco_py.MjSim(model)
        data = sim.data
        viewer = mujoco_py.MjViewer(sim)
    
    controller = TeleoperationController(model, data)
    controller.open_hand()
    
    print("="*60)
    print("  Dexterous Hand Teleoperation")
    print("="*60)
    print("Controls:")
    print("  Space - Close grip")
    print("  Shift - Open grip")
    print("  i/I - Index finger up/down")
    print("  m/M - Middle finger up/down")
    print("  r/R - Ring finger up/down")
    print("  p/P - Pinky finger up/down")
    print("  t/T - Thumb up/down")
    print("  q - Quit")
    print("="*60)
    
    key_states = {}
    
    def keyboard_callback(keycode):
        key = chr(keycode) if 32 <= keycode <= 126 else ''
        if key == 'q':
            print("Quitting...")
            return False
        key_states[key] = True
        return True
    
    def release_callback(keycode):
        key = chr(keycode) if 32 <= keycode <= 126 else ''
        key_states[key] = False
    
    running = True
    while running:
        controller.update_key_states(key_states)
        controller.update()
        
        if MUJOCO_VERSION == 'new':
            mujoco.mj_step(model, data)
            viewer.sync()
            if not viewer.is_running():
                break
        else:
            sim.step()
            viewer.render()
    
    if MUJOCO_VERSION == 'new':
        viewer.close()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--scene', default='assets/scenes/demo_arena.xml')
    args = parser.parse_args()
    run_teleop(args.scene)

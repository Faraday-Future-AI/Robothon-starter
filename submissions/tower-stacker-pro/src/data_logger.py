import os
import json
import datetime
import numpy as np
import mujoco

class DataLogger:
    def __init__(self, model, data, level_num, save_dir):
        self.model = model
        self.data = data
        self.level_num = level_num
        self.save_dir = save_dir
        
        self.pinch_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pinch")
        
        # Get body IDs of cubes
        self.cube_names = [f"cube{i}" for i in range(1, 9)]
        self.cube_body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in self.cube_names]
        
        self.trajectory_data = []
        self.start_time = datetime.datetime.now()

    def record_step(self, sim_time):
        # 1. Joint angles and velocities
        # Franka arm (7 joints) + 2 fingers = 9 joints
        # Let's read qpos and qvel
        joint_positions = self.data.qpos[:9].copy().tolist()
        joint_velocities = self.data.qvel[:9].copy().tolist()
        
        # 2. End-effector position and orientation
        ee_pos = self.data.site_xpos[self.pinch_site_id].copy().tolist()
        ee_mat = self.data.site_xmat[self.pinch_site_id].copy().tolist()
        
        # 3. Cube positions and orientations
        cubes_state = []
        for name, body_id in zip(self.cube_names, self.cube_body_ids):
            # Only record if cube is above floor (active)
            pos = self.data.xpos[body_id].copy()
            if pos[2] > 0.0:
                quat = self.data.xquat[body_id].copy().tolist()
                cubes_state.append({
                    "name": name,
                    "position": pos.tolist(),
                    "orientation": quat
                })
                
        # Append step record
        self.trajectory_data.append({
            "time_s": float(sim_time),
            "joint_positions": joint_positions,
            "joint_velocities": joint_velocities,
            "ee_position": ee_pos,
            "ee_orientation_mat": ee_mat,
            "cubes": cubes_state
        })

    def save_episode(self, success, cubes_stacked, final_height):
        # Ensure save directory exists
        os.makedirs(self.save_dir, exist_ok=True)
        
        timestamp_str = self.start_time.strftime("%Y%m%d_%H%M%S")
        filename = f"episode_{timestamp_str}_lvl{self.level_num}.json"
        filepath = os.path.join(self.save_dir, filename)
        
        episode_summary = {
            "timestamp": self.start_time.isoformat(),
            "level": int(self.level_num),
            "success": bool(success),
            "cubes_stacked": int(cubes_stacked),
            "final_height_m": float(final_height),
            "trajectory_steps": len(self.trajectory_data),
            "trajectory": self.trajectory_data
        }
        
        with open(filepath, 'w') as f:
            json.dump(episode_summary, f, indent=2)
            
        return filepath

import math
import random
import numpy as np
import mujoco

class SceneBuilder:
    def __init__(self, model, data, config):
        self.model = model
        self.data = data
        self.config = config
        
        # Get body IDs for platform and cubes
        self.platform_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "platform")
        self.cube_body_ids = []
        for i in range(1, 9):
            cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"cube{i}")
            if cube_id >= 0:
                self.cube_body_ids.append(cube_id)
                
        # Helper to get joint address in qpos
        self.cube_qpos_addrs = []
        for i in range(1, 9):
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"cube{i}_joint")
            if joint_id >= 0:
                self.cube_qpos_addrs.append(model.jnt_qposadr[joint_id])

        # Perturbation state variables
        self.pert_active = False
        self.pert_force = None
        self.pert_target_body = -1
        self.pert_target_idx = -1

    def setup_level(self, level_num):
        level_cfg = self.config['levels'][level_num]
        cube_count = level_cfg['cube_count']
        
        # 1. Reset all applied forces
        self.data.xfrc_applied[:] = 0.0
        
        # Reset robot arm joints to home position
        home_qpos = np.array(self.config['robot']['home_qpos'])
        for i in range(7):
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i+1}")
            if joint_id >= 0:
                q_addr = self.model.jnt_qposadr[joint_id]
                dof_addr = self.model.jnt_dofadr[joint_id]
                self.data.qpos[q_addr] = home_qpos[i]
                self.data.qvel[dof_addr] = 0.0
                
        # Reset gripper fingers to open (0.04m)
        for name in ["finger_joint1", "finger_joint2"]:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid >= 0:
                self.data.qpos[self.model.jnt_qposadr[jid]] = 0.04
                self.data.qvel[self.model.jnt_dofadr[jid]] = 0.0
        
        # 2. Position the platform
        platform_pos = np.array(self.config['robot']['platform_pos'])
        if level_cfg['tilted_platform']:
            # Tilt platform by tilt_angle_deg around a random horizontal axis
            angle_rad = math.radians(level_cfg.get('tilt_angle_deg', 5.0))
            # Random horizontal axis
            phi = random.uniform(0, 2 * math.pi)
            axis = np.array([math.cos(phi), math.sin(phi), 0.0])
            
            # Compute quaternion
            qw = math.cos(angle_rad / 2.0)
            qs = math.sin(angle_rad / 2.0)
            platform_quat = np.array([qw, axis[0]*qs, axis[1]*qs, axis[2]*qs])
        else:
            platform_quat = np.array([1.0, 0.0, 0.0, 0.0])
            
        # Set mocap platform position & quaternion
        platform_mocap_id = self.model.body_mocapid[self.platform_body_id]
        self.data.mocap_pos[platform_mocap_id] = platform_pos
        self.data.mocap_quat[platform_mocap_id] = platform_quat

        # 3. Position the cubes
        table_z = self.config['robot']['table_z']
        cube_half = self.config['robot']['cube_half_size']
        spawn_z = table_z + cube_half + 0.005 # slightly above table
        
        # Safe spawn zones relative to table center
        spawn_cfg = self.config['robot']['spawn_area']
        
        active_positions = []
        
        if not level_cfg['random_positions']:
            # Easy mode: pre-aligned line of 3 cubes on the left side of the table (fully reachable)
            start_y = -0.10
            y_spacing = 0.08
            for i in range(cube_count):
                x = 0.50
                y = start_y + i * y_spacing
                active_positions.append((x, y))
        else:
            # Medium/Hard mode: randomly position cubes ensuring no overlaps and full reachability
            min_dist = 0.075 # minimum distance between cube centers (cube side is 0.05)
            max_attempts = 200
            
            for i in range(cube_count):
                placed = False
                for _ in range(max_attempts):
                    x = random.uniform(spawn_cfg['x_min'], spawn_cfg['x_max'])
                    # Avoid spawning exactly on the platform
                    y = random.uniform(spawn_cfg['y_min'], spawn_cfg['y_max'])
                    
                    # Reachability envelope check under vertical gripper constraint
                    if abs(y) <= 0.10:
                        reachable = (0.44 <= x <= 0.65)
                    elif abs(y) <= 0.12:
                        reachable = (0.46 <= x <= 0.65)
                    elif abs(y) <= 0.15:
                        reachable = (0.48 <= x <= 0.62)
                    else:
                        reachable = False
                        
                    if not reachable:
                        continue
                        
                    # Distance to platform
                    dist_to_platform = math.hypot(x - platform_pos[0], y - platform_pos[1])
                    if dist_to_platform < 0.11: # buffer around platform
                        continue
                        
                    # Distance to previously placed cubes
                    too_close = False
                    for px, py in active_positions:
                        if math.hypot(x - px, y - py) < min_dist:
                            too_close = True
                            break
                            
                    if not too_close:
                        active_positions.append((x, y))
                        placed = True
                        break
                        
                if not placed:
                    # Safe pre-calculated fallback positions that are 100% reachable,
                    # non-overlapping, and away from the platform
                    fallback_positions = [
                        (0.544, 0.119),
                        (0.542, -0.139),
                        (0.441, -0.039),
                        (0.463, 0.12),
                        (0.612, -0.111),
                        (0.619, 0.123),
                        (0.466, -0.111),
                        (0.442, 0.038)
                    ]
                    x, y = fallback_positions[i]
                    active_positions.append((x, y))

        # Position active cubes and hide inactive ones
        for idx, body_id in enumerate(self.cube_body_ids):
            q_addr = self.cube_qpos_addrs[idx]
            if idx < len(active_positions):
                x, y = active_positions[idx]
                # freejoint qpos: [x, y, z, qw, qx, qy, qz]
                self.data.qpos[q_addr:q_addr+3] = [x, y, spawn_z]
                self.data.qpos[q_addr+3:q_addr+7] = [1.0, 0.0, 0.0, 0.0]
                # Reset velocities
                dof_addr = self.model.jnt_dofadr[self.model.body_jntadr[body_id]]
                self.data.qvel[dof_addr:dof_addr+6] = 0.0
            else:
                # Hide inactive cubes way under the floor
                self.data.qpos[q_addr:q_addr+3] = [0.0, 0.0, -5.0 - idx]
                self.data.qpos[q_addr+3:q_addr+7] = [1.0, 0.0, 0.0, 0.0]
                dof_addr = self.model.jnt_dofadr[self.model.body_jntadr[body_id]]
                self.data.qvel[dof_addr:dof_addr+6] = 0.0

        # Perform forward kinematics to update positions
        mujoco.mj_forward(self.model, self.data)

    def apply_perturbation(self, level_num, sim_time):
        level_cfg = self.config['levels'][level_num]
        if not level_cfg.get('perturbations', False):
            return None
            
        # Check if it's time to apply a perturbation
        interval = level_cfg.get('perturbation_interval_s', 2.0)
        cycle_time = sim_time % interval
        
        # Apply a pulse lasting 0.1 seconds every interval
        if cycle_time < 0.1:
            if not self.pert_active:
                # Start a new perturbation pulse
                self.pert_active = True
                
                # Generate a random force vector on xy-plane
                force_mag = level_cfg.get('perturbation_force', 0.15)
                theta = random.uniform(0, 2 * math.pi)
                self.pert_force = np.array([force_mag * math.cos(theta), force_mag * math.sin(theta), 0.0])
                
                # Select an active cube to apply the force to
                cube_count = level_cfg['cube_count']
                self.pert_target_idx = random.randint(0, cube_count - 1)
                self.pert_target_body = self.cube_body_ids[self.pert_target_idx]
                
                # Set force in xfrc_applied [body_id, fx, fy, fz, tx, ty, tz]
                self.data.xfrc_applied[self.pert_target_body, :3] = self.pert_force
                return f"Perturbation Pulse: force {force_mag:.2f}N applied to cube {self.pert_target_idx+1}"
            else:
                # Maintain the same force on the target cube during the pulse
                if self.pert_target_body >= 0:
                    self.data.xfrc_applied[self.pert_target_body, :3] = self.pert_force
                return None
        else:
            if self.pert_active:
                # Clear forces outside the active window
                self.data.xfrc_applied[:] = 0.0
                self.pert_active = False
                self.pert_target_body = -1
                self.pert_force = None
            return None

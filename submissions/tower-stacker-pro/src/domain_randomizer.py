import math
import random
import numpy as np
import mujoco

class DomainRandomizer:
    """
    Randomizes physics parameters for benchmark robustness testing.
    Platform tilt is bounded to prevent placement targets from
    exceeding the arm's reachable workspace.
    """
    
    MAX_TILT_DEG = 3.5  # was 8.0 — reduced to keep placement targets in workspace
    
    def __init__(self, model, data, config):
        self.model = model
        self.data = data
        self.config = config
        
        # Save nominal physical values for reset/scaling
        self.nominal_masses = self.model.body_mass.copy()
        self.nominal_inertias = self.model.body_inertia.copy()
        self.nominal_friction = self.model.geom_friction.copy()
        
        # Identify cube body IDs
        self.cube_body_ids = []
        for i in range(1, 9):
            cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"cube{i}")
            if cube_id >= 0:
                self.cube_body_ids.append(cube_id)

    def randomize_physics(self, level_num):
        """
        Randomizes physics parameters for the current episode:
        - Cube masses: 30g to 80g (nominal: 50g)
        - Contact friction: 70% to 130% of nominal friction
        - Platform tilt: Bounded by tower-height-aware max
        """
        # 1. Randomize Cube Masses and Inertias
        for body_id in self.cube_body_ids:
            # Nominal mass is typically 0.05
            nominal_m = self.nominal_masses[body_id]
            # Randomize between 30g (0.03) and 80g (0.08)
            new_m = random.uniform(0.03, 0.08)
            self.model.body_mass[body_id] = new_m
            
            # Scale inertia accordingly
            ratio = new_m / (nominal_m if nominal_m > 0 else 0.05)
            self.model.body_inertia[body_id] = self.nominal_inertias[body_id] * ratio
            
        # 2. Randomize Geom Frictions
        # Scale sliding, torsional, and rolling friction by factor in [0.7, 1.3]
        for geom_id in range(self.model.ngeom):
            scale_factor = random.uniform(0.7, 1.3)
            self.model.geom_friction[geom_id] = self.nominal_friction[geom_id] * scale_factor
            
        # 3. Randomize Platform Tilt (BOUNDED by tower height)
        if level_num in self.config['levels']:
            level_cfg = self.config['levels'][level_num]
            level_cfg['tilted_platform'] = True
            
            # Tower-height-aware tilt limit:
            # At tower top, lateral displacement = height * sin(tilt)
            # We want max 3cm displacement to stay in workspace
            cube_count = level_cfg.get('cube_count', 5)
            expected_tower_height = max(cube_count * 0.05, 0.10)  # 5cm per cube
            max_disp = 0.03  # max 3cm lateral displacement at tower top
            theoretical_max_rad = math.asin(min(1.0, max_disp / expected_tower_height))
            theoretical_max_deg = math.degrees(theoretical_max_rad)
            tilt_max = min(self.MAX_TILT_DEG, theoretical_max_deg)
            
            # Sqrt sampling: bias toward smaller tilt angles
            # This preserves randomization variance but reduces extreme cases
            u = random.random()
            level_cfg['tilt_angle_deg'] = tilt_max * math.sqrt(u)
            
    def reset_physics(self):
        """
        Resets the physics model to the nominal values.
        """
        self.model.body_mass[:] = self.nominal_masses
        self.model.body_inertia[:] = self.nominal_inertias
        self.model.geom_friction[:] = self.nominal_friction

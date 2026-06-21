import json
import random
import numpy as np
import mujoco

class DomainRandomizer:
    def __init__(self, model, config_path="configs/stress_tests.json"):
        self.model = model
        with open(config_path, "r") as f:
            self.config = json.load(f)

    def randomize(self):
        hot_cell_idx = random.randint(0, 5)
        jitter = self.config.get('pose_jitter', 0.01)
        connector_jitter = self.config.get('connector_jitter', 0.005)
        
        tray_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'tray')
        if tray_body_id != -1:
            self.model.body_pos[tray_body_id][0] += random.uniform(-jitter, jitter)
            self.model.body_pos[tray_body_id][1] += random.uniform(-jitter, jitter)
            
        conn_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'connector')
        if conn_body_id != -1:
            self.model.body_pos[conn_body_id][0] += random.uniform(-connector_jitter, connector_jitter)
            self.model.body_pos[conn_body_id][1] += random.uniform(-connector_jitter, connector_jitter)
            
        return hot_cell_idx

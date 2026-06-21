import numpy as np
import mujoco

class Sensors:
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.touch1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, 'touch1')
        self.touch2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, 'touch2')
        self.touch1_adr = model.sensor_adr[self.touch1_id]
        self.touch2_adr = model.sensor_adr[self.touch2_id]

    def get_touch_force(self):
        f1 = self.data.sensordata[self.touch1_adr]
        f2 = self.data.sensordata[self.touch2_adr]
        return (f1 + f2) / 2.0

    def is_contacting(self, threshold=0.005):
        return self.get_touch_force() > threshold

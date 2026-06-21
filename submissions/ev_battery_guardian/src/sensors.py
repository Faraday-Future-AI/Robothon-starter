import mujoco
import numpy as np


def _name_id(model, object_type, name):
    object_id = mujoco.mj_name2id(model, object_type, name)
    if object_id < 0:
        raise ValueError(f"Missing MuJoCo name: {name}")
    return object_id


class Sensors:
    def __init__(self, model, data, temperatures_norm):
        self.model = model
        self.data = data
        self.temperatures_norm = np.asarray(temperatures_norm, dtype=float)
        self.sensor_ids = {
            name: _name_id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
            for name in ("touch_left", "touch_right", "button_press_touch", "thermal_probe_pos")
        }
        self.cell_body_ids = [
            _name_id(model, mujoco.mjtObj.mjOBJ_BODY, f"cell_{index}") for index in range(6)
        ]
        self.connector_body_id = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, "connector")
        self.latch_joint_id = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, "latch_joint")
        self.button_joint_id = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, "button_joint")

    def _scalar_sensor(self, name):
        sensor_id = self.sensor_ids[name]
        return float(self.data.sensordata[self.model.sensor_adr[sensor_id]])

    def _vector_sensor(self, name):
        sensor_id = self.sensor_ids[name]
        address = self.model.sensor_adr[sensor_id]
        dimension = self.model.sensor_dim[sensor_id]
        return self.data.sensordata[address : address + dimension].copy()

    def touch_forces(self):
        return self._scalar_sensor("touch_left"), self._scalar_sensor("touch_right")

    def grip_force(self):
        return max(self.touch_forces())

    def dual_contact(self, threshold):
        left, right = self.touch_forces()
        return left > threshold and right > threshold

    def button_touch(self):
        return self._scalar_sensor("button_press_touch")

    def probe_position(self):
        return self._vector_sensor("thermal_probe_pos")

    def cell_position(self, index):
        return self.data.xpos[self.cell_body_ids[index]].copy()

    def connector_position(self):
        return self.data.xpos[self.connector_body_id].copy()

    def body_speed(self, body_id):
        return float(np.linalg.norm(self.data.cvel[body_id, 3:6]))

    def cell_speed(self, index):
        return self.body_speed(self.cell_body_ids[index])

    def connector_speed(self):
        return self.body_speed(self.connector_body_id)

    def latch_angle(self):
        return float(self.data.qpos[self.model.jnt_qposadr[self.latch_joint_id]])

    def button_depth(self):
        qpos = float(self.data.qpos[self.model.jnt_qposadr[self.button_joint_id]])
        return max(0.0, -qpos)

    def thermal_reading(self, xy_tolerance):
        probe = self.probe_position()
        errors = [np.linalg.norm(probe[:2] - self.cell_position(index)[:2]) for index in range(6)]
        index = int(np.argmin(errors))
        if errors[index] <= xy_tolerance:
            return index, float(self.temperatures_norm[index])
        return -1, 0.0


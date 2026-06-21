import numpy as np
import mujoco

LEG_NAMES = ['FL', 'FR', 'RL', 'RR']
JOINT_NAMES = ['abduction', 'rotation', 'hip', 'knee']

OBJ_SENSOR = mujoco.mjtObj.mjOBJ_SENSOR
OBJ_GEOM = mujoco.mjtObj.mjOBJ_GEOM


def _sid(model, name):
    return mujoco.mj_name2id(model, OBJ_SENSOR, name)


def _sensor_data(model, data, name):
    sid = _sid(model, name)
    addr = model.sensor_adr[sid]
    dim = model.sensor_dim[sid]
    return data.sensordata[addr:addr + dim].copy()


def read_joints(model, data):
    positions = {}
    velocities = {}
    for leg in LEG_NAMES:
        for joint in JOINT_NAMES:
            pname = f'{leg}_{joint}_pos'
            vname = f'{leg}_{joint}_vel'
            positions[pname] = float(_sensor_data(model, data, pname))
            velocities[vname] = float(_sensor_data(model, data, vname))
    return {'positions': positions, 'velocities': velocities}


def read_imu(model, data):
    return {
        'gyro': _sensor_data(model, data, 'torso_gyro'),
        'accelerometer': _sensor_data(model, data, 'torso_accel'),
    }


def read_feet(model, data):
    foot_positions = {}
    foot_contacts = {}
    for leg in LEG_NAMES:
        foot_positions[leg] = _sensor_data(model, data, f'{leg}_foot_pos')
        foot_contacts[leg] = _check_foot_contact(model, data, leg)
    return {'positions': foot_positions, 'contacts': foot_contacts}


def _check_foot_contact(model, data, leg):
    for i in range(data.ncon):
        c = data.contact[i]
        g1 = mujoco.mj_id2name(model, OBJ_GEOM, c.geom1) or ''
        g2 = mujoco.mj_id2name(model, OBJ_GEOM, c.geom2) or ''
        if f'{leg}_foot' in g1 or f'{leg}_foot' in g2:
            return True
    return False


def read_force(model, data):
    forces = {}
    for leg in LEG_NAMES:
        forces[leg] = _sensor_data(model, data, f'{leg}_foot_force')
    return forces


def read_lidar(model, data):
    return {
        'forward': float(_sensor_data(model, data, 'rangefinder')),
        'down': float(_sensor_data(model, data, 'rangefinder_down')),
    }


def read_all(model, data):
    return {
        'joints': read_joints(model, data),
        'imu': read_imu(model, data),
        'feet': read_feet(model, data),
        'forces': read_force(model, data),
        'lidar': read_lidar(model, data),
    }

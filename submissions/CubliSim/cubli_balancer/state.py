from __future__ import annotations

import math

import numpy as np


CUBE_HALF_SIZE = 0.18
PLATFORM_TOP_Z = 0.05
CORNER_AXIS_BODY = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector
    return vector / norm


def quat_from_two_vectors(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return a MuJoCo wxyz quaternion rotating source onto target."""

    source = normalize(source)
    target = normalize(target)
    dot = float(np.dot(source, target))

    if dot < -0.999999:
        axis = normalize(np.cross(source, np.array([1.0, 0.0, 0.0])))
        if np.linalg.norm(axis) == 0.0:
            axis = normalize(np.cross(source, np.array([0.0, 1.0, 0.0])))
        return np.array([0.0, axis[0], axis[1], axis[2]])

    cross = np.cross(source, target)
    quat = np.array([1.0 + dot, cross[0], cross[1], cross[2]])
    return normalize(quat)


def quat_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return np.array(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ]
    )


def axis_angle_quat(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = normalize(axis)
    half = 0.5 * angle_rad
    return np.array([math.cos(half), *(math.sin(half) * axis)])


def rotation_matrix_from_quat(mujoco, quat: np.ndarray) -> np.ndarray:
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, quat)
    return rotation.reshape(3, 3)


def corner_balance_pose(mujoco, tilt_deg: float = 4.0, support_z: float = PLATFORM_TOP_Z) -> tuple[np.ndarray, np.ndarray]:
    """Return position and quaternion with one cube corner touching the floor."""

    quat = quat_from_two_vectors(CORNER_AXIS_BODY, np.array([0.0, 0.0, 1.0]))
    if tilt_deg:
        tilt = axis_angle_quat(np.array([0.0, 1.0, 0.0]), math.radians(tilt_deg))
        quat = normalize(quat_multiply(tilt, quat))

    rotation = rotation_matrix_from_quat(mujoco, quat)
    corners = np.array(
        [
            [sx, sy, sz]
            for sx in (-CUBE_HALF_SIZE, CUBE_HALF_SIZE)
            for sy in (-CUBE_HALF_SIZE, CUBE_HALF_SIZE)
            for sz in (-CUBE_HALF_SIZE, CUBE_HALF_SIZE)
        ]
    )
    min_corner_z = np.min((rotation @ corners.T).T[:, 2])
    position = np.array([0.0, 0.0, support_z - min_corner_z + 0.002])
    return position, quat


def set_corner_balance_state(mujoco, model, data, tilt_deg: float = 4.0) -> None:
    position, quat = corner_balance_pose(mujoco, tilt_deg=tilt_deg)
    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    data.qpos[0:3] = position
    data.qpos[3:7] = quat
    if model.nmocap:
        data.mocap_pos[0] = np.array([0.0, 0.0, 0.025])
        data.mocap_quat[0] = np.array([1.0, 0.0, 0.0, 0.0])
    mujoco.mj_forward(model, data)


def target_alignment_error(rotation_matrix: np.ndarray) -> float:
    target_world = rotation_matrix @ CORNER_AXIS_BODY
    return math.degrees(math.acos(float(np.clip(target_world[2], -1.0, 1.0))))

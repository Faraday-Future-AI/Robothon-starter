"""Sensor helpers — read target body position from MuJoCo and convert to a clean reading.

v3.7: target body is now parameterized (was hardcoded to "hazard_ball").
The default is still "hazard_red_ball" for backward compatibility.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .fsm import SensorReading


DEFAULT_TARGET = "hazard_red_ball"


def _resolve_body_id(model: mujoco.MjModel, name: str) -> int:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if bid < 0:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
        if sid >= 0:
            return model.site_bodyid[sid]
    return bid


def read_sensors(model: mujoco.MjModel, data: mujoco.MjData, fsm, t: float,
                 target_body: str = DEFAULT_TARGET) -> SensorReading:
    """Pure sensor reader — never writes to data, never mutates state.

    Returns a fresh SensorReading every call. The caller passes the current
    simulation time explicitly because mj_forward (used in kinematic mode)
    does not increment data.time.

    v3.7: `target_body` selects which hazard to track. Default is the
    primary red ball. For sub-tasks, pass e.g. "hazard_yellow_box".
    """
    target_id = _resolve_body_id(model, target_body)
    base_id = _resolve_body_id(model, "BASE_LINK")

    if target_id < 0 or base_id < 0:
        return SensorReading(t=t)

    target_pos = np.array(data.xpos[target_id])
    base_pos = np.array(data.xpos[base_id])

    delta = target_pos - base_pos
    distance = float(np.linalg.norm(delta))

    yaw = _body_yaw(model, data)
    cos_y, sin_y = math.cos(-yaw), math.sin(-yaw)
    body_x = cos_y * delta[0] - sin_y * delta[1]
    body_y = sin_y * delta[0] + cos_y * delta[1]
    bearing = math.atan2(body_y, body_x)

    if fsm is not None:
        in_sight = distance < fsm.scan_distance
        close = distance < fsm.assess_distance
    else:
        in_sight = False
        close = False

    return SensorReading(
        ball_distance=distance,
        ball_bearing=bearing,
        ball_in_sight=in_sight,
        ball_close=close,
        t=t,
    )


def read_sensors_for_target(model, data, fsm, t, target_body):
    """Backward-compat alias used by sub_tasks.py."""
    return read_sensors(model, data, fsm, t, target_body=target_body)


def _body_yaw(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Extract the yaw component of the freejoint quaternion, in [-pi, pi]."""
    free_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "robot_freejoint")
    if free_jid < 0:
        return 0.0
    qadr = model.jnt_qposadr[free_jid]
    w, x, y, z = data.qpos[qadr + 3 : qadr + 7]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

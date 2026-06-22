from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

from . import bridge_names
from .hand_sensors import contact_audit, frame_mat, frame_pos, id_for, sensor_values


def nose_touches(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
    return {name.replace("nose_touch_", ""): float(sensor_values(model, data, name)[0]) for name in bridge_names.NOSE_TOUCH_SENSORS}


def connector_socket_contacts(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    total_force = 0.0
    peak_force = 0.0
    for i in range(int(data.ncon)):
        con = data.contact[i]
        g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(con.geom1)) or f"geom_{con.geom1}"
        g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(con.geom2)) or f"geom_{con.geom2}"
        if not (g1.startswith("connector_") or g2.startswith("connector_")):
            continue
        if not (g1.startswith("socket_") or g2.startswith("socket_")):
            continue
        force = np.zeros(6, dtype=float)
        mujoco.mj_contactForce(model, data, i, force)
        normal = float(abs(force[0]))
        total_force += normal
        peak_force = max(peak_force, normal)
        rows.append(
            {
                "geom1": g1,
                "geom2": g2,
                "normal_force_n": round(normal, 8),
                "point": [round(float(v), 8) for v in con.pos],
                "normal": [round(float(v), 8) for v in con.frame[:3]],
            }
        )
    return {
        "contact_count": len(rows),
        "total_force_n": round(total_force, 8),
        "peak_force_n": round(peak_force, 8),
        "pairs": rows,
    }


def socket_relative_metrics(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
    tip = frame_pos(model, data, "connector_tip")
    socket_entrance = frame_pos(model, data, "socket_entrance")
    socket_frame = frame_pos(model, data, "socket_frame")
    connector_mat = frame_mat(model, data, "connector_frame")
    socket_mat = frame_mat(model, data, "socket_frame")
    rel_tip = socket_mat.T @ (tip - socket_entrance)
    rel_center = socket_mat.T @ (frame_pos(model, data, "connector_frame") - socket_frame)
    rel_rot = socket_mat.T @ connector_mat
    roll, pitch, yaw = _mat_to_xyz_deg(rel_rot)
    return {
        "insertion_depth_m": round(float(rel_tip[0]), 8),
        "lateral_error_m": round(float(math.hypot(rel_tip[1], rel_tip[2])), 8),
        "socket_local_y_m": round(float(rel_tip[1]), 8),
        "socket_local_z_m": round(float(rel_tip[2]), 8),
        "connector_center_x_m": round(float(rel_center[0]), 8),
        "roll_error_deg": round(roll, 8),
        "pitch_error_deg": round(pitch, 8),
        "yaw_error_deg": round(yaw, 8),
    }


def _mat_to_xyz_deg(mat: np.ndarray) -> tuple[float, float, float]:
    sy = max(-1.0, min(1.0, float(mat[0, 2])))
    pitch = math.asin(sy)
    cp = math.cos(pitch)
    if abs(cp) > 1e-8:
        roll = math.atan2(-float(mat[1, 2]), float(mat[2, 2]))
        yaw = math.atan2(-float(mat[0, 1]), float(mat[0, 0]))
    else:
        roll = math.atan2(float(mat[2, 1]), float(mat[1, 1]))
        yaw = 0.0
    return (math.degrees(roll), math.degrees(pitch), math.degrees(yaw))


def bridge_contact_summary(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, Any]:
    grasp = contact_audit(model, data)
    socket = connector_socket_contacts(model, data)
    return {
        "connector_socket": socket,
        "per_pad_contact_force": grasp.per_pad_contact_force,
        "total_actual_pad_contact_force_n": grasp.total_actual_pad_contact_force_n,
        "connector_hand_contact_count": grasp.connector_hand_contact_count,
        "pad_connector_contact_pairs": list(grasp.pad_connector_contact_pairs),
    }

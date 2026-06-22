from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from . import names
from .scene import id_for


@dataclass(frozen=True)
class ContactSummary:
    peak_force_n: float
    total_force_n: float
    contact_count: int
    axial_force_n: float
    connector_contact_count: int
    connector_socket_contact_count: int


def sensor_slice(model: mujoco.MjModel, name: str) -> slice:
    sensor_id = id_for(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    adr = int(model.sensor_adr[sensor_id])
    dim = int(model.sensor_dim[sensor_id])
    return slice(adr, adr + dim)


def sensor_value(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> np.ndarray:
    return data.sensordata[sensor_slice(model, name)].copy()


def scalar_sensor(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> float:
    return float(sensor_value(model, data, name)[0])


def touch_vector(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
    return {name.replace("touch_", ""): scalar_sensor(model, data, name) for name in names.TOUCH_SENSORS}


def stage_positions(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    return np.array([scalar_sensor(model, data, f"{joint}_pos") for joint in names.STAGE_JOINTS], dtype=float)


def stage_velocities(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    return np.array([scalar_sensor(model, data, f"{joint}_vel") for joint in names.STAGE_JOINTS], dtype=float)


def compliance_positions(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
    return {
        "x": scalar_sensor(model, data, "compliance_x_pos"),
        "y": scalar_sensor(model, data, "compliance_y_pos"),
        "z": scalar_sensor(model, data, "compliance_z_pos"),
        "roll": scalar_sensor(model, data, "compliance_roll_pos"),
        "pitch": scalar_sensor(model, data, "compliance_pitch_pos"),
        "yaw": scalar_sensor(model, data, "compliance_yaw_pos"),
    }


def compliance_velocities(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
    return {
        "x": scalar_sensor(model, data, "compliance_x_vel"),
        "y": scalar_sensor(model, data, "compliance_y_vel"),
        "z": scalar_sensor(model, data, "compliance_z_vel"),
        "roll": scalar_sensor(model, data, "compliance_roll_vel"),
        "pitch": scalar_sensor(model, data, "compliance_pitch_vel"),
        "yaw": scalar_sensor(model, data, "compliance_yaw_vel"),
    }


def wrist_wrench(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, tuple[float, float, float]]:
    # MuJoCo force/torque sensors report components in the sensor site's local frame.
    return {
        "force": tuple(float(v) for v in sensor_value(model, data, "wrist_force")),
        "torque": tuple(float(v) for v in sensor_value(model, data, "wrist_torque")),
    }


def actuator_forces(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
    return {
        "x": scalar_sensor(model, data, "act_stage_x_force"),
        "y": scalar_sensor(model, data, "act_stage_y_force"),
        "z": scalar_sensor(model, data, "act_stage_z_force"),
    }


def site_pos(model: mujoco.MjModel, data: mujoco.MjData, site_name: str) -> np.ndarray:
    site_id = id_for(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    return data.site_xpos[site_id].copy()


def site_xmat(model: mujoco.MjModel, data: mujoco.MjData, site_name: str) -> np.ndarray:
    site_id = id_for(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    return data.site_xmat[site_id].reshape(3, 3).copy()


def socket_local_xyz_errors_deg(socket_rot: np.ndarray, connector_rot: np.ndarray) -> dict[str, float]:
    """Return roll/pitch/yaw from R_socket.T @ R_connector using an XYZ convention."""

    rel = socket_rot.T @ connector_rot
    roll = math.degrees(math.atan2(-rel[1, 2], rel[2, 2]))
    pitch = math.degrees(math.atan2(rel[0, 2], math.hypot(rel[0, 0], rel[0, 1])))
    yaw = math.degrees(math.atan2(-rel[0, 1], rel[0, 0]))
    return {
        "roll_error_deg": roll,
        "pitch_error_deg": pitch,
        "yaw_error_deg": yaw,
    }


def insertion_metrics(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
    tip = site_pos(model, data, "connector_tip")
    entrance = site_pos(model, data, "socket_entrance")
    socket_frame = site_pos(model, data, "socket_frame")
    socket_rot = site_xmat(model, data, "socket_frame")
    connector_rot = site_xmat(model, data, "connector_frame")
    axis = socket_rot[:, 0]
    lateral_y_axis = socket_rot[:, 1]
    lateral_z_axis = socket_rot[:, 2]
    depth = float(np.dot(tip - entrance, axis))
    connector_rel = tip - socket_frame
    lateral_y = float(np.dot(connector_rel, lateral_y_axis))
    lateral_z = float(np.dot(connector_rel, lateral_z_axis))
    lateral_error = math.hypot(lateral_y, lateral_z)
    orientation = socket_local_xyz_errors_deg(socket_rot, connector_rot)
    return {
        "insertion_depth_m": depth,
        "lateral_y_m": lateral_y,
        "lateral_z_m": lateral_z,
        "lateral_error_m": lateral_error,
        **orientation,
    }


def _geom_name(model: mujoco.MjModel, geom_id: int) -> str:
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(geom_id)) or f"<geom:{geom_id}>"


def _contact_force_world(contact: mujoco.MjContact, force: np.ndarray) -> np.ndarray:
    frame = np.asarray(contact.frame, dtype=float).reshape(3, 3)
    return frame.T @ force[:3]


def contact_pair_rows(model: mujoco.MjModel, data: mujoco.MjData) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    force = np.zeros(6, dtype=float)
    for idx in range(data.ncon):
        contact = data.contact[idx]
        mujoco.mj_contactForce(model, data, idx, force)
        geom1 = _geom_name(model, contact.geom1)
        geom2 = _geom_name(model, contact.geom2)
        world_force = _contact_force_world(contact, force)
        rows.append(
            {
                "idx": int(idx),
                "geom1": geom1,
                "geom2": geom2,
                "pair": " :: ".join(sorted((geom1, geom2))),
                "normal_force_n": float(force[0]),
                "tangent_force_norm_n": float(np.linalg.norm(force[1:3])),
                "force_norm_n": float(np.linalg.norm(force[:3])),
                "world_force": [float(v) for v in world_force],
                "pos": [float(v) for v in contact.pos],
                "normal_world": [float(v) for v in contact.frame[:3]],
            }
        )
    return rows


def contact_summary(model: mujoco.MjModel, data: mujoco.MjData) -> ContactSummary:
    peak = 0.0
    total = 0.0
    axial = 0.0
    connector_count = 0
    connector_socket_count = 0
    force = np.zeros(6, dtype=float)
    for idx in range(data.ncon):
        contact = data.contact[idx]
        mujoco.mj_contactForce(model, data, idx, force)
        mag = float(np.linalg.norm(force[:3]))
        peak = max(peak, mag)
        total += mag
        world_force = _contact_force_world(contact, force)
        axial = max(axial, abs(float(world_force[0])))
        geom1 = _geom_name(model, contact.geom1)
        geom2 = _geom_name(model, contact.geom2)
        has_connector = geom1.startswith("connector_") or geom2.startswith("connector_")
        has_socket = geom1.startswith("socket_") or geom2.startswith("socket_")
        connector_count += int(has_connector)
        connector_socket_count += int(has_connector and has_socket)
    return ContactSummary(
        peak_force_n=peak,
        total_force_n=total,
        contact_count=int(data.ncon),
        axial_force_n=axial,
        connector_contact_count=connector_count,
        connector_socket_contact_count=connector_socket_count,
    )


def finite_state(data: mujoco.MjData) -> bool:
    return bool(
        np.isfinite(data.qpos).all()
        and np.isfinite(data.qvel).all()
        and np.isfinite(data.ctrl).all()
        and np.isfinite(data.sensordata).all()
    )

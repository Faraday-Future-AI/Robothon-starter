from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from . import hand_names


def id_for(model: mujoco.MjModel, obj_type: mujoco.mjtObj, name: str) -> int:
    obj_id = mujoco.mj_name2id(model, obj_type, name)
    if obj_id < 0:
        raise KeyError(f"missing MuJoCo object {obj_type.name}: {name}")
    return int(obj_id)


def sensor_values(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> np.ndarray:
    sensor_id = id_for(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    adr = int(model.sensor_adr[sensor_id])
    dim = int(model.sensor_dim[sensor_id])
    return np.array(data.sensordata[adr : adr + dim], dtype=float)


def joint_value(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> float:
    joint_id = id_for(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    adr = int(model.jnt_qposadr[joint_id])
    return float(data.qpos[adr])


def joint_velocity(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> float:
    joint_id = id_for(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    adr = int(model.jnt_dofadr[joint_id])
    return float(data.qvel[adr])


def stage_positions(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[float, ...]:
    return tuple(joint_value(model, data, name) for name in hand_names.STAGE_JOINTS)


def stage_velocities(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[float, ...]:
    return tuple(joint_velocity(model, data, name) for name in hand_names.STAGE_JOINTS)


def compliance_positions(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[float, ...]:
    return tuple(joint_value(model, data, name) for name in hand_names.COMPLIANCE_JOINTS)


def compliance_velocities(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[float, ...]:
    return tuple(joint_velocity(model, data, name) for name in hand_names.COMPLIANCE_JOINTS)


def finger_positions(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[float, ...]:
    return tuple(joint_value(model, data, name) for name in hand_names.FINGER_JOINTS)


def finger_velocities(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[float, ...]:
    return tuple(joint_velocity(model, data, name) for name in hand_names.FINGER_JOINTS)


def fingertip_touches(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
    return {digit: float(sensor_values(model, data, f"touch_{digit}")[0]) for digit in hand_names.DIGITS}


def palm_touch(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    return float(sensor_values(model, data, "touch_palm")[0])


def wrist_wrench(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, tuple[float, float, float]]:
    return {
        "force": tuple(float(v) for v in sensor_values(model, data, "wrist_force")),
        "torque": tuple(float(v) for v in sensor_values(model, data, "wrist_torque")),
    }


def actuator_forces(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
    out: dict[str, float] = {}
    for actuator in hand_names.ALL_ACTUATORS:
        out[actuator] = float(sensor_values(model, data, f"{actuator}_force")[0])
    return out


def frame_pos(model: mujoco.MjModel, data: mujoco.MjData, site: str) -> np.ndarray:
    site_id = id_for(model, mujoco.mjtObj.mjOBJ_SITE, site)
    return np.array(data.site_xpos[site_id], dtype=float)


def frame_mat(model: mujoco.MjModel, data: mujoco.MjData, site: str) -> np.ndarray:
    site_id = id_for(model, mujoco.mjtObj.mjOBJ_SITE, site)
    return np.array(data.site_xmat[site_id], dtype=float).reshape(3, 3)


def finite_state(data: mujoco.MjData) -> bool:
    return bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all() and np.isfinite(data.ctrl).all())


@dataclass(frozen=True)
class ContactAudit:
    contact_count: int
    connector_contact_count: int
    cradle_contact_count: int
    connector_cradle_contact: bool
    connector_hand_contact_count: int
    pairs: tuple[dict[str, Any], ...]
    per_pad_contact_force: dict[str, float]
    all_digit_connector_force: dict[str, float]
    pad_connector_contact_pairs: tuple[str, ...]
    palm_connector_contact_pairs: tuple[str, ...]
    proximal_connector_contact_pairs: tuple[str, ...]
    total_actual_pad_contact_force_n: float
    palm_connector_force_n: float
    total_hand_connector_force_n: float
    total_connector_force_n: float


def _geom_name(model: mujoco.MjModel, geom_id: int) -> str:
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(geom_id)) or f"geom_{geom_id}"


def contact_audit(model: mujoco.MjModel, data: mujoco.MjData) -> ContactAudit:
    connector_terms = ("connector_",)
    cradle_terms = ("cradle_",)
    hand_terms = ("palm_", "thumb_", "index_", "middle_", "ring_", "little_")
    per_pad = {digit: 0.0 for digit in hand_names.DIGITS}
    all_digit = {digit: 0.0 for digit in hand_names.DIGITS}
    pad_pairs: list[str] = []
    palm_pairs: list[str] = []
    proximal_pairs: list[str] = []
    pairs: list[dict[str, Any]] = []
    connector_contact_count = 0
    cradle_contact_count = 0
    connector_cradle = False
    connector_hand = 0
    total_connector_force = 0.0
    palm_connector_force = 0.0
    total_hand_connector_force = 0.0
    for i in range(int(data.ncon)):
        con = data.contact[i]
        g1 = _geom_name(model, con.geom1)
        g2 = _geom_name(model, con.geom2)
        force = np.zeros(6, dtype=float)
        mujoco.mj_contactForce(model, data, i, force)
        normal = float(abs(force[0]))
        has_connector = g1.startswith(connector_terms) or g2.startswith(connector_terms)
        has_cradle = g1.startswith(cradle_terms) or g2.startswith(cradle_terms)
        has_hand = g1.startswith(hand_terms) or g2.startswith(hand_terms)
        if has_connector:
            connector_contact_count += 1
            total_connector_force += normal
        if has_cradle:
            cradle_contact_count += 1
        if has_connector and has_cradle:
            connector_cradle = True
        if has_connector and has_hand:
            connector_hand += 1
            total_hand_connector_force += normal
        palm_contact = has_connector and (g1 == "palm_grip_pad" or g2 == "palm_grip_pad")
        if palm_contact:
            palm_connector_force += normal
            palm_pairs.append(f"{g1}::{g2}")
        for digit in hand_names.DIGITS:
            digit_geoms = (g1.startswith(f"{digit}_"), g2.startswith(f"{digit}_"))
            pad_contact = has_connector and (g1 == f"{digit}_pad" or g2 == f"{digit}_pad")
            if has_connector and any(digit_geoms):
                all_digit[digit] += normal
                if pad_contact:
                    per_pad[digit] += normal
                    pad_pairs.append(f"{g1}::{g2}")
                else:
                    proximal_pairs.append(f"{g1}::{g2}")
        pairs.append(
            {
                "geom1": g1,
                "geom2": g2,
                "normal_force_n": round(normal, 6),
                "pos": [round(float(v), 6) for v in con.pos],
                "normal": [round(float(v), 6) for v in con.frame[:3]],
            }
        )
    return ContactAudit(
        contact_count=int(data.ncon),
        connector_contact_count=connector_contact_count,
        cradle_contact_count=cradle_contact_count,
        connector_cradle_contact=connector_cradle,
        connector_hand_contact_count=connector_hand,
        pairs=tuple(pairs),
        per_pad_contact_force={k: round(v, 6) for k, v in per_pad.items()},
        all_digit_connector_force={k: round(v, 6) for k, v in all_digit.items()},
        pad_connector_contact_pairs=tuple(sorted(set(pad_pairs))),
        palm_connector_contact_pairs=tuple(sorted(set(palm_pairs))),
        proximal_connector_contact_pairs=tuple(sorted(set(proximal_pairs))),
        total_actual_pad_contact_force_n=round(sum(per_pad.values()), 6),
        palm_connector_force_n=round(palm_connector_force, 6),
        total_hand_connector_force_n=round(total_hand_connector_force, 6),
        total_connector_force_n=round(total_connector_force, 6),
    )


def relative_pose_metrics(model: mujoco.MjModel, data: mujoco.MjData, reference: dict[str, Any]) -> dict[str, float]:
    connector_pos = frame_pos(model, data, "connector_frame")
    palm_pos = frame_pos(model, data, "palm_frame")
    connector_mat = frame_mat(model, data, "connector_frame")
    palm_mat = frame_mat(model, data, "palm_frame")
    rel_translation = palm_mat.T @ (connector_pos - palm_pos)
    initial_rel = np.array(reference["connector_rel_translation"], dtype=float)
    translation_drift = float(np.linalg.norm(rel_translation - initial_rel))
    rel_rot = palm_mat.T @ connector_mat
    initial_rot = np.array(reference["connector_rel_rotation"], dtype=float).reshape(3, 3)
    delta_rot = initial_rot.T @ rel_rot
    trace = max(-1.0, min(3.0, float(np.trace(delta_rot))))
    angle = math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0))))
    start_pos = np.array(reference["initial_connector_pos"], dtype=float)
    lift_height = float(connector_pos[2] - start_pos[2])
    transport = float(np.linalg.norm((connector_pos - start_pos)[:2]))
    return {
        "lift_height_m": round(lift_height, 8),
        "transport_distance_m": round(transport, 8),
        "translation_drift_m": round(translation_drift, 8),
        "orientation_drift_deg": round(angle, 8),
    }


def make_reference(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, Any]:
    connector_pos = frame_pos(model, data, "connector_frame")
    palm_pos = frame_pos(model, data, "palm_frame")
    connector_mat = frame_mat(model, data, "connector_frame")
    palm_mat = frame_mat(model, data, "palm_frame")
    rel_translation = palm_mat.T @ (connector_pos - palm_pos)
    rel_rotation = palm_mat.T @ connector_mat
    return {
        "initial_connector_pos": [float(v) for v in connector_pos],
        "connector_rel_translation": [float(v) for v in rel_translation],
        "connector_rel_rotation": [float(v) for v in rel_rotation.reshape(-1)],
    }

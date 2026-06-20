"""Sensor suite for the ARSA-X surgical perception layer.

Provides instrument pose tracking, needle pose estimation, contact force
sensing, and joint state tracking by reading MuJoCo data structures.
"""

from __future__ import annotations

import mujoco
import numpy as np


class SensorSuite:
    """Reads simulation state to provide a perception-layer API."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data

    # ---- pose tracking -------------------------------------------------------

    def body_pos(self, name: str) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            return np.zeros(3)
        return self.data.xpos[bid].copy()

    def body_quat(self, name: str) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            return np.array([1.0, 0.0, 0.0, 0.0])
        return self.data.xquat[bid].copy()

    def needle_pose(self) -> dict:
        """Return position, orientation, and velocity of the surgical needle."""
        return {
            "pos": self.body_pos("needle").tolist(),
            "quat": self.body_quat("needle").tolist(),
            "vel": self.data.cvel[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "needle")
            ].copy().tolist(),
        }

    def instrument_pose(self, name: str) -> dict:
        """Return the end-effector (attachment site) pose."""
        return {
            "pos": self.body_pos("attachment").tolist(),
            "quat": self.body_quat("attachment").tolist(),
        }

    # ---- joint state ---------------------------------------------------------

    def joint_pos(self, name: str) -> float:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            return 0.0
        qpos_addr = int(self.model.jnt_qposadr[jid])
        return float(self.data.qpos[qpos_addr])

    def joint_vel(self, name: str) -> float:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            return 0.0
        return float(self.data.qvel[jid])

    def all_joint_states(self) -> dict[str, float]:
        states = {}
        for i in range(self.model.njnt):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
            if name:
                states[name] = self.joint_pos(name)
        return states

    # ---- force / contact sensing ---------------------------------------------

    def contact_forces(self, body_name: str) -> list[dict]:
        """Return all contact forces acting on a specific body."""
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            return []

        results = []
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            geom1_body = self.model.geom_bodyid[c.geom1]
            geom2_body = self.model.geom_bodyid[c.geom2]
            if bid in (int(geom1_body), int(geom2_body)):
                results.append({
                    "dist": float(c.dist),
                    "friction": c.friction[:2].copy().tolist(),
                    "normal": c.frame[:3].copy().tolist(),
                    "force": (c.friction[:2] * c.priority).tolist(),
                    "geom1": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1)),
                    "geom2": mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2)),
                })
        return results

    def needle_grasp_force(self) -> float:
        """Return the estimated grasp force on the needle (sum of contact normals)."""
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "needle")
        if bid < 0:
            return 0.0
        total = 0.0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(self.model.geom_bodyid[c.geom1]), int(self.model.geom_bodyid[c.geom2])
            if bid in (g1, g2):
                total += np.linalg.norm(c.frame[:3]) * abs(c.dist)
        return float(total)

    def is_needle_grasped(self, threshold: float = 0.01) -> bool:
        """Return True if the needle is held (contact force exceeds threshold)."""
        return self.needle_grasp_force() > threshold

    # ---- raw sensor data -----------------------------------------------------

    def raw_sensor(self, name: str) -> np.ndarray | None:
        """Read raw sensor data by name from the sensordata array.

        Returns None if the sensor is not found.  Supports force, torque,
        and joint-position sensors.
        """
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if sid < 0:
            return None
        adr = int(self.model.sensor_adr[sid])
        dim = int(self.model.sensor_dim[sid])
        return self.data.sensordata[adr: adr + dim].copy()

    def wrist_force(self) -> np.ndarray | None:
        """Return the 3-axis force at the wrist (N)."""
        return self.raw_sensor("sensor_wrist_force")

    def wrist_torque(self) -> np.ndarray | None:
        """Return the 3-axis torque at the wrist (Nm)."""
        return self.raw_sensor("sensor_wrist_torque")

    # ---- tissue state --------------------------------------------------------

    def tissue_contact_map(self) -> np.ndarray:
        """Return a (rows, cols) array of tissue sphere displacements."""
        # Returns the displacement of each sphere in the spring mesh
        displacements = []
        rows, cols = 5, 4
        for r in range(rows):
            row_d = []
            for c in range(cols):
                # Get sphere body position vs rest position
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"tissue_s_{r}_{c}")
                if bid < 0:
                    row_d.append(0.0)
                else:
                    spacing_x = 0.038
                    spacing_y = 0.032
                    rx = 0.45 + (c - (cols - 1) / 2) * spacing_x
                    ry = -0.02 + (r - (rows - 1) / 2) * spacing_y
                    rest = np.array([rx, ry, 0.370])
                    d = np.linalg.norm(self.data.xpos[bid] - rest)
                    row_d.append(float(d))
            displacements.append(row_d)
        return np.array(displacements)

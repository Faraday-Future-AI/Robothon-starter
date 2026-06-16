"""LEAP-hand kinematic/contact interface.

Thin, side-effect-free wrappers over a loaded MuJoCo model so the controller can
talk in terms of *fingers*, *fingertips*, and *object pose* instead of raw index
arithmetic. Everything here reads from an ``MjModel`` / ``MjData`` pair; nothing
steps the simulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

SCENE_PATH = Path(__file__).resolve().parent.parent / "assets" / "leap_hand" / "dexlab_scene.xml"

# Finger -> ordered (actuator, joint) names. Each LEAP finger is a 4-DoF chain.
FINGERS: dict[str, list[str]] = {
    "index": ["if_mcp", "if_rot", "if_pip", "if_dip"],
    "middle": ["mf_mcp", "mf_rot", "mf_pip", "mf_dip"],
    "ring": ["rf_mcp", "rf_rot", "rf_pip", "rf_dip"],
    "thumb": ["th_cmc", "th_axl", "th_mcp", "th_ipl"],
}
FINGERTIP_GEOM = {"index": "if_tip", "middle": "mf_tip", "ring": "rf_tip", "thumb": "th_tip"}
OBJECT_GEOM = "obj_core"
OBJECT_SITE = "obj_site"


def _id(model: mujoco.MjModel, objtype: int, name: str) -> int:
    idx = mujoco.mj_name2id(model, objtype, name)
    if idx < 0:
        raise ValueError(f"missing {name!r} in model")
    return idx


@dataclass
class HandModel:
    """Resolved indices + helpers for one loaded model."""

    model: mujoco.MjModel
    finger_dofs: dict[str, np.ndarray] = field(default_factory=dict)
    finger_qadr: dict[str, np.ndarray] = field(default_factory=dict)
    finger_act: dict[str, np.ndarray] = field(default_factory=dict)
    tip_geom: dict[str, int] = field(default_factory=dict)
    tip_body: dict[str, int] = field(default_factory=dict)
    obj_geom: int = -1
    obj_site: int = -1
    obj_qadr: int = -1
    obj_dofadr: int = -1

    geom_finger: dict[int, str] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path | str = SCENE_PATH) -> "HandModel":
        model = mujoco.MjModel.from_xml_path(str(path))
        self = cls(model=model)
        for finger, joints in FINGERS.items():
            dofs, qadr, acts = [], [], []
            for j in joints:
                jid = _id(model, mujoco.mjtObj.mjOBJ_JOINT, j)
                dofs.append(model.jnt_dofadr[jid])
                qadr.append(model.jnt_qposadr[jid])
                acts.append(_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{j}_act"))
            self.finger_dofs[finger] = np.array(dofs, dtype=int)
            self.finger_qadr[finger] = np.array(qadr, dtype=int)
            self.finger_act[finger] = np.array(acts, dtype=int)
            self.tip_geom[finger] = _id(model, mujoco.mjtObj.mjOBJ_GEOM, FINGERTIP_GEOM[finger])
            self.tip_body[finger] = model.geom_bodyid[self.tip_geom[finger]]
        self.obj_geom = _id(model, mujoco.mjtObj.mjOBJ_GEOM, OBJECT_GEOM)
        self.obj_site = _id(model, mujoco.mjtObj.mjOBJ_SITE, OBJECT_SITE)
        free_jid = _id(model, mujoco.mjtObj.mjOBJ_JOINT, "obj_free")
        self.obj_qadr = model.jnt_qposadr[free_jid]
        self.obj_dofadr = model.jnt_dofadr[free_jid]

        # Map every collision geom to the finger it belongs to (by body-name
        # prefix), so contact is detected on link pads, not just the tip geom.
        prefix = {"if": "index", "mf": "middle", "rf": "ring", "th": "thumb"}
        for gid in range(model.ngeom):
            bid = model.geom_bodyid[gid]
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            finger = prefix.get(bname[:2])
            if finger is not None:
                self.geom_finger[gid] = finger
        return self

    # --- object state -----------------------------------------------------
    def obj_pos(self, data: mujoco.MjData) -> np.ndarray:
        return data.site_xpos[self.obj_site].copy()

    def obj_quat(self, data: mujoco.MjData) -> np.ndarray:
        """World-frame object orientation as wxyz quaternion."""
        xmat = data.site_xmat[self.obj_site].reshape(3, 3)
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, xmat.flatten())
        return quat

    def obj_yaw(self, data: mujoco.MjData) -> float:
        """Rotation about the world +z axis (the reorientation axis), in rad."""
        q = self.obj_quat(data)
        # yaw from wxyz quaternion
        w, x, y, z = q
        return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))

    def obj_angvel_z(self, data: mujoco.MjData) -> float:
        """World-frame angular velocity of the object about +z (rad/s)."""
        adr = self.model.sensor_adr[_id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "obj_angvel")]
        return float(data.sensordata[adr + 2])

    def tip_pos(self, data: mujoco.MjData, finger: str) -> np.ndarray:
        return data.geom_xpos[self.tip_geom[finger]].copy()

    # --- jacobians --------------------------------------------------------
    def tip_jacobian(self, data: mujoco.MjData, finger: str) -> np.ndarray:
        """3x4 translational Jacobian of the fingertip w.r.t. that finger's joints."""
        jacp = np.zeros((3, self.model.nv))
        mujoco.mj_jac(self.model, data, jacp, None, self.tip_pos(data, finger),
                      self.tip_body[finger])
        return jacp[:, self.finger_dofs[finger]]

    # --- contact ----------------------------------------------------------
    def fingertip_contacts(self, data: mujoco.MjData) -> dict[str, float]:
        """Normal contact force (N) between each fingertip geom and the object.

        Returns 0.0 for fingers not currently touching the object.
        """
        forces = {f: 0.0 for f in FINGERS}
        ft = np.zeros(6)
        for i in range(data.ncon):
            con = data.contact[i]
            g1, g2 = con.geom1, con.geom2
            if self.obj_geom not in (g1, g2):
                continue
            other = g1 if g2 == self.obj_geom else g2
            finger = self.geom_finger.get(other)
            if finger is None:
                continue
            mujoco.mj_contactForce(self.model, data, i, ft)
            forces[finger] += abs(float(ft[0]))  # normal component
        return forces

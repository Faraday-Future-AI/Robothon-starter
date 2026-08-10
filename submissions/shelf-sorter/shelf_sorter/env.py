"""Thin, well documented wrapper around the ShelfSorter MJCF model.

The wrapper exposes exactly what a controller needs: a fixed-rate stepping
function, a structured observation dictionary built from the MJCF sensors, and
a small number of task predicates (grasp detection, bin occupancy). Everything
else stays in plain MuJoCo so the model remains easy to inspect.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Sequence, Tuple

import mujoco
import numpy as np

SCENE_PATH = Path(__file__).resolve().parents[1] / "scenes" / "shelf_sorter.xml"

ARM_JOINTS: Tuple[str, ...] = (
    "joint_pan",
    "joint_lift",
    "joint_elbow",
    "joint_roll",
    "joint_pitch",
    "joint_yaw",
)
FINGER_JOINTS: Tuple[str, ...] = ("joint_finger_left", "joint_finger_right")
PARCEL_COLOURS: Tuple[str, ...] = ("red", "green", "blue")

TABLE_HEIGHT = 0.40
PARCEL_HALF_SIZE = 0.022
GRIPPER_OPEN = 0.030
GRIPPER_CLOSED = 0.011
GRASP_FORCE_THRESHOLD = 0.4


def downward_quat(yaw: float) -> np.ndarray:
    """Quaternion for a tool frame pointing straight down with the given yaw."""
    q_yaw = np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)])
    q_flip = np.array([0.0, 1.0, 0.0, 0.0])
    result = np.zeros(4)
    mujoco.mju_mulQuat(result, q_yaw, q_flip)
    return result


@dataclass
class EnvConfig:
    """Configuration for a ShelfSorter episode."""

    scene_path: Path = SCENE_PATH
    control_hz: float = 50.0
    seed: int = 0
    randomise_layout: bool = True
    parcel_x_range: Tuple[float, float] = (0.40, 0.48)
    parcel_y_jitter: float = 0.030
    parcel_yaw_jitter: float = 0.45


class ShelfSorterEnv:
    """MuJoCo environment for the ShelfSorter long-horizon sorting task."""

    def __init__(self, config: EnvConfig | None = None) -> None:
        self.config = config or EnvConfig()

        scene_path = Path(self.config.scene_path)
        if not scene_path.is_file():
            raise FileNotFoundError("MJCF scene not found: " + str(scene_path))

        self.model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(self.config.seed)

        substeps = 1.0 / (self.config.control_hz * self.model.opt.timestep)
        self.n_substeps = max(1, int(round(substeps)))

        self.arm_joint_ids = np.asarray(
            [self._joint_id(name) for name in ARM_JOINTS], dtype=int
        )
        self.arm_qpos_adr = np.asarray(
            [self.model.jnt_qposadr[j] for j in self.arm_joint_ids], dtype=int
        )
        self.home_key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")

        self._sensor_slices: Dict[str, slice] = {}
        for index in range(self.model.nsensor):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, index)
            start = int(self.model.sensor_adr[index])
            self._sensor_slices[name] = slice(start, start + int(self.model.sensor_dim[index]))

        self.reset()

    # ------------------------------------------------------------------ setup

    def _joint_id(self, name: str) -> int:
        joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise ValueError("joint not found in model: " + name)
        return joint_id

    def _parcel_qpos_adr(self, colour: str) -> int:
        return int(self.model.jnt_qposadr[self._joint_id("parcel_" + colour + "_free")])

    def reset(self) -> Dict[str, np.ndarray]:
        """Reset to the home keyframe and optionally randomise the parcel layout."""
        if self.home_key_id >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.home_key_id)
        else:
            mujoco.mj_resetData(self.model, self.data)

        if self.config.randomise_layout:
            self._randomise_parcels()

        self.data.ctrl[:6] = self.data.qpos[self.arm_qpos_adr]
        self.data.ctrl[6:] = GRIPPER_OPEN
        mujoco.mj_forward(self.model, self.data)
        return self.observation()

    def _randomise_parcels(self) -> None:
        low, high = self.config.parcel_x_range
        nominal_y = {"red": -0.20, "green": 0.0, "blue": 0.20}
        for colour in PARCEL_COLOURS:
            adr = self._parcel_qpos_adr(colour)
            x = float(self.rng.uniform(low, high))
            y = nominal_y[colour] + float(
                self.rng.uniform(-self.config.parcel_y_jitter, self.config.parcel_y_jitter)
            )
            yaw = float(
                self.rng.uniform(-self.config.parcel_yaw_jitter, self.config.parcel_yaw_jitter)
            )
            self.data.qpos[adr : adr + 3] = (x, y, TABLE_HEIGHT + PARCEL_HALF_SIZE + 0.001)
            self.data.qpos[adr + 3 : adr + 7] = (
                math.cos(0.5 * yaw),
                0.0,
                0.0,
                math.sin(0.5 * yaw),
            )
        self.data.qvel[:] = 0.0

    # ------------------------------------------------------------- simulation

    def set_arm_target(self, joint_targets: Sequence[float]) -> None:
        self.data.ctrl[:6] = np.asarray(joint_targets, dtype=float)

    def set_gripper(self, width: float) -> None:
        self.data.ctrl[6:] = float(width)

    def step(self) -> Dict[str, np.ndarray]:
        """Advance the simulation by one control period."""
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
        return self.observation()

    @property
    def control_dt(self) -> float:
        return self.n_substeps * self.model.opt.timestep

    @property
    def time(self) -> float:
        return float(self.data.time)

    # ------------------------------------------------------------ observation

    def sensor(self, name: str) -> np.ndarray:
        return np.array(self.data.sensordata[self._sensor_slices[name]], dtype=float)

    @property
    def arm_qpos(self) -> np.ndarray:
        return np.array(self.data.qpos[self.arm_qpos_adr], dtype=float)

    @property
    def ee_pos(self) -> np.ndarray:
        return np.array(self.data.site_xpos[self.ee_site_id], dtype=float)

    @property
    def ee_quat(self) -> np.ndarray:
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self.ee_site_id])
        return quat

    @property
    def gripper_width(self) -> float:
        left = float(self.sensor("pos_finger_left")[0])
        right = float(self.sensor("pos_finger_right")[0])
        return 0.5 * (left + right)

    def parcel_pos(self, colour: str) -> np.ndarray:
        return self.sensor("parcel_" + colour + "_pos")

    def bin_pos(self, colour: str) -> np.ndarray:
        site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "bin_" + colour + "_site")
        return np.array(self.data.site_xpos[site_id], dtype=float)

    def observation(self) -> Dict[str, np.ndarray]:
        """Structured observation assembled from the MJCF sensor suite."""
        observation: Dict[str, np.ndarray] = {
            "time": np.array([self.time]),
            "arm_qpos": self.arm_qpos,
            "arm_qvel": np.array(
                [
                    float(self.sensor("vel_" + key)[0])
                    for key in ("pan", "lift", "elbow", "roll", "pitch", "yaw")
                ]
            ),
            "ee_pos": self.sensor("ee_pos"),
            "ee_quat": self.sensor("ee_quat"),
            "ee_linvel": self.sensor("ee_linvel"),
            "gripper_width": np.array([self.gripper_width]),
            "touch": np.array(
                [float(self.sensor("touch_left")[0]), float(self.sensor("touch_right")[0])]
            ),
            "wrist_force": self.sensor("wrist_force"),
            "wrist_torque": self.sensor("wrist_torque"),
            "gripper_range": self.sensor("gripper_range"),
            "ctrl": np.array(self.data.ctrl, dtype=float),
        }
        for colour in PARCEL_COLOURS:
            observation["parcel_" + colour] = self.parcel_pos(colour)
        return observation

    # ------------------------------------------------------------- predicates

    def is_grasping(self, colour: str) -> bool:
        """True when both pads report contact and the parcel is off the bench."""
        left = float(self.sensor("touch_left")[0])
        right = float(self.sensor("touch_right")[0])
        lifted = float(self.parcel_pos(colour)[2]) > TABLE_HEIGHT + PARCEL_HALF_SIZE + 0.02
        return left > GRASP_FORCE_THRESHOLD and right > GRASP_FORCE_THRESHOLD and lifted

    def parcel_in_bin(self, colour: str) -> bool:
        parcel = self.parcel_pos(colour)
        target = self.bin_pos(colour)
        planar = float(np.linalg.norm(parcel[:2] - target[:2]))
        return planar < 0.048 and float(parcel[2]) < TABLE_HEIGHT + 0.075

    def task_progress(self) -> Dict[str, bool]:
        return {colour: self.parcel_in_bin(colour) for colour in PARCEL_COLOURS}

    def is_solved(self) -> bool:
        return all(self.task_progress().values())

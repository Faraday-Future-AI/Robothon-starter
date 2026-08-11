"""The BinBot Sorter simulation environment.

BinBotEnv owns the MuJoCo model/data pair and exposes a small, explicit API:

    env = BinBotEnv()
    obs = env.reset(seed=0)
    while not env.done:
        env.command_pose(target_pos, target_quat)
        obs = env.step()

The class deliberately avoids a Gym dependency - the task is a scripted /
teleoperated manipulation problem, and a plain object keeps the data-collection
and evaluation scripts readable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import mujoco
import numpy as np

from .controller import ArmController, GripperController
from .kinematics import DiffIK

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "binbot_scene.xml"

ARM_JOINTS: Tuple[str, ...] = (
    "j1_yaw",
    "j2_pitch",
    "j3_pitch",
    "j4_pitch",
    "j5_roll",
    "j6_pitch",
)
ARM_ACTUATORS: Tuple[str, ...] = ("a_j1", "a_j2", "a_j3", "a_j4", "a_j5", "a_j6")

# Folded "ready" posture: the tool points down over the middle of the bench.
HOME_QPOS = np.array([0.0, 0.55, 1.15, 1.30, 0.0, 0.0])

CUBES: Tuple[Tuple[str, str], ...] = (
    ("cube_red_1", "red"),
    ("cube_red_2", "red"),
    ("cube_blue_1", "blue"),
    ("cube_blue_2", "blue"),
)
BIN_BODIES: Dict[str, str] = {"red": "bin_red", "blue": "bin_blue"}

CUBE_HALF_SIZE = 0.024
TABLE_HEIGHT = 0.40
BIN_INNER_HALF = 0.088
BIN_RIM_HEIGHT = 0.07


@dataclass
class EnvConfig:
    """Everything a run needs, in one inspectable place."""

    model_path: Path = DEFAULT_MODEL_PATH
    control_hz: float = 50.0
    seed: int | None = None

    # domain randomisation
    randomize_layout: bool = True
    randomize_physics: bool = True
    spawn_x: Tuple[float, float] = (0.29, 0.53)
    spawn_y: Tuple[float, float] = (-0.20, 0.20)
    spawn_yaw: Tuple[float, float] = (-0.6, 0.6)
    min_cube_separation: float = 0.085
    friction_jitter: float = 0.18
    mass_jitter: float = 0.25

    # episode bookkeeping
    max_episode_seconds: float = 90.0
    settle_seconds: float = 0.35


class BinBotEnv:
    """A 6-DoF arm sorting coloured cubes into colour-matched bins."""

    def __init__(self, config: EnvConfig | None = None) -> None:
        self.cfg = config or EnvConfig()

        model_path = Path(self.cfg.model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"MuJoCo model not found at {model_path}. "
                "Run the scripts from the submission folder or pass an explicit path."
            )

        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)

        self.n_substeps = max(
            1, int(round((1.0 / self.cfg.control_hz) / self.model.opt.timestep))
        )
        self.control_dt = self.n_substeps * self.model.opt.timestep

        self.arm = ArmController(self.model, self.data, ARM_JOINTS, ARM_ACTUATORS)
        self.gripper = GripperController(self.model, self.data)
        self.ik = DiffIK(
            self.model,
            joint_names=ARM_JOINTS,
            site_name="grasp_site",
            rest_pose=HOME_QPOS,
        )

        self.cube_names: List[str] = [name for name, _ in CUBES]
        self.cube_colour: Dict[str, str] = dict(CUBES)
        self._cube_qpos_adr = {
            name: self.model.joint(f"fj_{name}").qposadr[0] for name in self.cube_names
        }
        self._cube_qvel_adr = {
            name: self.model.joint(f"fj_{name}").dofadr[0] for name in self.cube_names
        }
        self._cube_geom_ids = {
            name: self.model.geom(f"g_{name}").id for name in self.cube_names
        }
        self._cube_body_ids = {name: self.model.body(name).id for name in self.cube_names}
        self._bin_positions = {
            colour: self.model.body(body).pos.copy() for colour, body in BIN_BODIES.items()
        }
        self._drop_site_ids = {
            colour: self.model.site(f"drop_{colour}").id for colour in BIN_BODIES
        }

        # pristine copies so randomisation never accumulates drift
        self._nominal_friction = self.model.geom_friction.copy()
        self._nominal_mass = self.model.body_mass.copy()

        self._rng = np.random.default_rng(self.cfg.seed)
        self.step_count = 0
        self.last_ik_result = None

    # ------------------------------------------------------------------ layout
    @property
    def sim_time(self) -> float:
        return float(self.data.time)

    @property
    def done(self) -> bool:
        return self.all_sorted or self.sim_time >= self.cfg.max_episode_seconds

    def bin_position(self, colour: str) -> np.ndarray:
        return self._bin_positions[colour].copy()

    def drop_position(self, colour: str) -> np.ndarray:
        return self.data.site_xpos[self._drop_site_ids[colour]].copy()

    def _sample_layout(self) -> List[np.ndarray]:
        """Rejection-sample non-overlapping cube positions on the bench."""
        placed: List[np.ndarray] = []
        for _ in range(len(self.cube_names)):
            for _attempt in range(200):
                candidate = np.array(
                    [
                        self._rng.uniform(*self.cfg.spawn_x),
                        self._rng.uniform(*self.cfg.spawn_y),
                        TABLE_HEIGHT + CUBE_HALF_SIZE + 0.002,
                    ]
                )
                if all(
                    np.linalg.norm(candidate[:2] - other[:2])
                    >= self.cfg.min_cube_separation
                    for other in placed
                ):
                    placed.append(candidate)
                    break
            else:  # pragma: no cover - only if the bench is absurdly crowded
                raise RuntimeError("could not find a free spawn slot for a cube")
        return placed

    def _randomize_physics(self) -> None:
        self.model.geom_friction[:] = self._nominal_friction
        self.model.body_mass[:] = self._nominal_mass
        if not self.cfg.randomize_physics:
            return
        for name in self.cube_names:
            geom_id = self._cube_geom_ids[name]
            scale = 1.0 + self._rng.uniform(
                -self.cfg.friction_jitter, self.cfg.friction_jitter
            )
            self.model.geom_friction[geom_id, 0] = (
                self._nominal_friction[geom_id, 0] * scale
            )
            body_id = self._cube_body_ids[name]
            self.model.body_mass[body_id] = self._nominal_mass[body_id] * (
                1.0 + self._rng.uniform(-self.cfg.mass_jitter, self.cfg.mass_jitter)
            )

    # ------------------------------------------------------------------- reset
    def reset(self, seed: int | None = None) -> Dict[str, Any]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        mujoco.mj_resetData(self.model, self.data)
        self._randomize_physics()

        self.arm.reset(HOME_QPOS)
        self.gripper.reset(opened=True)

        positions = (
            self._sample_layout()
            if self.cfg.randomize_layout
            else [
                self.model.body(name).pos.copy() for name in self.cube_names
            ]
        )
        for name, pos in zip(self.cube_names, positions):
            adr = self._cube_qpos_adr[name]
            yaw = (
                self._rng.uniform(*self.cfg.spawn_yaw)
                if self.cfg.randomize_layout
                else 0.0
            )
            self.data.qpos[adr : adr + 3] = pos
            self.data.qpos[adr + 3 : adr + 7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
            vadr = self._cube_qvel_adr[name]
            self.data.qvel[vadr : vadr + 6] = 0.0

        mujoco.mj_forward(self.model, self.data)

        # let the cubes settle onto the bench before the policy starts
        for _ in range(int(self.cfg.settle_seconds / self.control_dt)):
            self.arm.hold()
            self.gripper.update(self.control_dt)
            for _ in range(self.n_substeps):
                mujoco.mj_step(self.model, self.data)

        self.data.time = 0.0
        self.step_count = 0
        return self.observe()

    # -------------------------------------------------------------- actuation
    def command_joints(self, q_desired: Sequence[float]) -> np.ndarray:
        return self.arm.command(q_desired, self.control_dt)

    def command_pose(
        self,
        target_pos: Sequence[float],
        target_quat: Sequence[float] | None = None,
    ) -> np.ndarray:
        """Solve IK for a Cartesian target and forward it to the joint servo."""
        result = self.ik.solve(
            target_pos, target_quat, q_init=self.arm.measured_qpos()
        )
        self.last_ik_result = result
        return self.command_joints(result.qpos)

    def step(self) -> Dict[str, Any]:
        """Advance the physics by one control tick."""
        self.gripper.update(self.control_dt)
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)
        self.step_count += 1
        return self.observe()

    # ----------------------------------------------------------- observations
    def cube_pose(self, name: str) -> Tuple[np.ndarray, np.ndarray]:
        adr = self._cube_qpos_adr[name]
        pos = self.data.qpos[adr : adr + 3].copy()
        quat = self.data.qpos[adr + 3 : adr + 7].copy()
        return pos, quat

    def cube_yaw(self, name: str) -> float:
        _, quat = self.cube_pose(name)
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, quat)
        mat = mat.reshape(3, 3)
        return float(np.arctan2(mat[1, 0], mat[0, 0]))

    def ee_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        site_id = self.model.site("grasp_site").id
        pos = self.data.site_xpos[site_id].copy()
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[site_id])
        return pos, quat

    def is_in_bin(self, name: str) -> bool:
        """True when a cube rests inside its colour-matched bin."""
        colour = self.cube_colour[name]
        centre = self.bin_position(colour)
        pos, _ = self.cube_pose(name)
        inside_xy = bool(np.all(np.abs(pos[:2] - centre[:2]) < BIN_INNER_HALF))
        below_rim = bool(pos[2] < centre[2] + BIN_RIM_HEIGHT)
        above_floor = bool(pos[2] > centre[2])
        return inside_xy and below_rim and above_floor

    def is_misplaced(self, name: str) -> bool:
        """True when a cube ended up in the bin of the wrong colour."""
        wrong = "blue" if self.cube_colour[name] == "red" else "red"
        centre = self.bin_position(wrong)
        pos, _ = self.cube_pose(name)
        return bool(
            np.all(np.abs(pos[:2] - centre[:2]) < BIN_INNER_HALF)
            and pos[2] < centre[2] + BIN_RIM_HEIGHT
        )

    def has_fallen(self, name: str) -> bool:
        pos, _ = self.cube_pose(name)
        return bool(pos[2] < TABLE_HEIGHT - 0.10)

    @property
    def sorted_names(self) -> List[str]:
        return [n for n in self.cube_names if self.is_in_bin(n)]

    @property
    def all_sorted(self) -> bool:
        return len(self.sorted_names) == len(self.cube_names)

    def pending_cubes(self) -> List[str]:
        return [
            n
            for n in self.cube_names
            if not self.is_in_bin(n) and not self.is_misplaced(n) and not self.has_fallen(n)
        ]

    def observe(self) -> Dict[str, Any]:
        """A flat, JSON-friendly snapshot used for logging and datasets."""
        ee_pos, ee_quat = self.ee_pose()
        obs: Dict[str, Any] = {
            "time": self.sim_time,
            "step": self.step_count,
            "arm_qpos": self.arm.measured_qpos(),
            "arm_qvel": self.arm.measured_qvel(),
            "arm_ctrl": self.arm.setpoint.copy(),
            "ee_pos": ee_pos,
            "ee_quat": ee_quat,
            "gripper_width": self.gripper.width,
            "gripper_contact": self.gripper.contact_forces(),
            "sensordata": self.data.sensordata.copy(),
            "sorted": len(self.sorted_names),
        }
        for name in self.cube_names:
            pos, quat = self.cube_pose(name)
            obs[f"{name}_pos"] = pos
            obs[f"{name}_quat"] = quat
            obs[f"{name}_in_bin"] = self.is_in_bin(name)
        return obs

    def summary(self) -> Dict[str, Any]:
        """Per-episode metrics consumed by evaluate.py."""
        return {
            "sim_time": round(self.sim_time, 3),
            "control_steps": self.step_count,
            "n_cubes": len(self.cube_names),
            "n_sorted": len(self.sorted_names),
            "n_misplaced": sum(self.is_misplaced(n) for n in self.cube_names),
            "n_dropped": sum(self.has_fallen(n) for n in self.cube_names),
            "success": self.all_sorted,
        }


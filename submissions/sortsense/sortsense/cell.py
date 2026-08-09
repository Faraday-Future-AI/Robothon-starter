"""High level wrapper around the SortSense MuJoCo cell.

`SortSenseCell` owns the `MjModel`/`MjData` pair and exposes the small vocabulary
the task layer needs: reset (with domain randomisation), Cartesian moves through
the IK solver, gripper actuation, sensor access, wrist load measurement and the
two status lamps.  Every simulation step is broadcast to registered hooks, which
is how the video recorder and the dataset logger plug in without the control code
knowing anything about them.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Dict, Iterable, Sequence

import mujoco
import numpy as np

from .kinematics import DifferentialIK, tool_down_quat

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "scene.xml"


def smoothstep(alpha: float) -> float:
    """C1 continuous 0->1 blend, used for all joint space interpolation."""
    a = min(max(float(alpha), 0.0), 1.0)
    return a * a * (3.0 - 2.0 * a)


class SortSenseCell:
    """The robot cell: model, sensors, motion primitives and scene bookkeeping."""

    ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
    PARCELS = ("parcel_a", "parcel_b", "parcel_c", "parcel_d")

    HOME_QPOS = (0.0, 0.6, 1.4, 0.0, 1.1416, 0.0)
    GRASP_YAW = math.pi / 2.0          # jaws close along the world x axis
    GRIPPER_OPEN = 0.050
    GRIPPER_GRASP = 0.0225
    GRIPPER_LIMITS = (0.012, 0.052)

    TABLE_HEIGHT = 0.40
    PARCEL_HALF = 0.022
    WEIGH_POSE = (0.26, 0.00, 0.62)    # fixed pose where every parcel is weighed
    LIFT_HEIGHT = 0.56
    APPROACH_HEIGHT = 0.53
    DROP_HEIGHT = 0.55

    LAMP_COLOURS = {
        "idle": (0.16, 0.16, 0.18, 1.0),
        "active": (0.95, 0.95, 0.55, 1.0),
        "light": (0.25, 0.75, 1.00, 1.0),
        "heavy": (1.00, 0.62, 0.15, 1.0),
    }

    # ---------------------------------------------------------------- lifecycle
    def __init__(self, model_path: str | Path | None = None, *, seed: int = 0) -> None:
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL
        if not self.model_path.exists():
            raise FileNotFoundError(f"MJCF not found: {self.model_path}")
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)

        self.dt = float(self.model.opt.timestep)
        self.gravity = float(abs(self.model.opt.gravity[2]))
        self.hooks: list[Callable[["SortSenseCell"], None]] = []
        self.step_count = 0

        self._sensor_index: Dict[str, tuple[int, int]] = {}
        for i in range(self.model.nsensor):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, i)
            if name:
                self._sensor_index[name] = (int(self.model.sensor_adr[i]),
                                            int(self.model.sensor_dim[i]))

        self._arm_qpos_ids = np.asarray(
            [int(self.model.jnt_qposadr[self._id(mujoco.mjtObj.mjOBJ_JOINT, j)])
             for j in self.ARM_JOINTS], dtype=int)
        self._arm_dof_ids = np.asarray(
            [int(self.model.jnt_dofadr[self._id(mujoco.mjtObj.mjOBJ_JOINT, j)])
             for j in self.ARM_JOINTS], dtype=int)
        self._arm_act_ids = np.asarray(
            [self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{j}") for j in self.ARM_JOINTS],
            dtype=int)
        self._finger_act_ids = np.asarray(
            [self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, "act_finger_left"),
             self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, "act_finger_right")], dtype=int)
        self._finger_qpos_ids = np.asarray(
            [int(self.model.jnt_qposadr[self._id(mujoco.mjtObj.mjOBJ_JOINT, "finger_left_joint")]),
             int(self.model.jnt_qposadr[self._id(mujoco.mjtObj.mjOBJ_JOINT, "finger_right_joint")])],
            dtype=int)
        self._tcp_site = self._id(mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self._home_key = self._id(mujoco.mjtObj.mjOBJ_KEY, "home")

        self.ik = DifferentialIK(self.model, "tcp", self.ARM_JOINTS,
                                 rest_pose=self.HOME_QPOS)

        self.nominal_masses = {p: float(self.model.body_mass[self._id(mujoco.mjtObj.mjOBJ_BODY, p)])
                               for p in self.PARCELS}
        self.true_masses = dict(self.nominal_masses)
        self.reset(randomize=False)

    def _id(self, objtype, name: str) -> int:
        idx = mujoco.mj_name2id(self.model, objtype, name)
        if idx < 0:
            raise ValueError(f"'{name}' not found in {self.model_path.name}")
        return idx

    # ------------------------------------------------------------------- resets
    def reset(self, *, randomize: bool = False, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._home_key)
        self.set_masses(self.sample_masses() if randomize else self.nominal_masses)
        if randomize:
            self.jitter_parcels()
        for which in ("light", "heavy"):
            self.set_lamp(which, "idle")
        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0

    def sample_masses(self) -> Dict[str, float]:
        """Half of the parcels are light, half heavy, order shuffled."""
        classes = ["light", "light", "heavy", "heavy"]
        self.rng.shuffle(classes)
        masses = {}
        for parcel, cls in zip(self.PARCELS, classes):
            masses[parcel] = float(self.rng.uniform(0.040, 0.120) if cls == "light"
                                   else self.rng.uniform(0.280, 0.480))
        return masses

    def set_masses(self, masses: Dict[str, float]) -> None:
        for name, mass in masses.items():
            bid = self._id(mujoco.mjtObj.mjOBJ_BODY, name)
            old = float(self.model.body_mass[bid])
            if old > 1e-9:
                self.model.body_inertia[bid] *= mass / old
            self.model.body_mass[bid] = float(mass)
        mujoco.mj_setConst(self.model, self.data)
        self.true_masses = {k: float(v) for k, v in masses.items()}

    def jitter_parcels(self) -> None:
        for name in self.PARCELS:
            adr = int(self.model.jnt_qposadr[
                self._id(mujoco.mjtObj.mjOBJ_JOINT, f"{name}_free")])
            self.data.qpos[adr + 0] += self.rng.uniform(-0.015, 0.015)
            self.data.qpos[adr + 1] += self.rng.uniform(-0.010, 0.010)
            yaw = self.rng.uniform(-0.25, 0.25)
            self.data.qpos[adr + 3] = math.cos(yaw / 2.0)
            self.data.qpos[adr + 4] = 0.0
            self.data.qpos[adr + 5] = 0.0
            self.data.qpos[adr + 6] = math.sin(yaw / 2.0)

    # -------------------------------------------------------------------- hooks
    def add_hook(self, hook: Callable[["SortSenseCell"], None]) -> None:
        self.hooks.append(hook)

    @contextmanager
    def hooked(self, *hooks: Callable[["SortSenseCell"], None]):
        for hook in hooks:
            self.hooks.append(hook)
        try:
            yield self
        finally:
            for hook in hooks:
                if hook in self.hooks:
                    self.hooks.remove(hook)

    # ------------------------------------------------------------------- states
    @property
    def arm_qpos(self) -> np.ndarray:
        return self.data.qpos[self._arm_qpos_ids].copy()

    @property
    def arm_qvel(self) -> np.ndarray:
        return self.data.qvel[self._arm_dof_ids].copy()

    @property
    def gripper_width(self) -> float:
        return float(self.data.qpos[self._finger_qpos_ids].mean())

    @property
    def tcp_pos(self) -> np.ndarray:
        return self.data.site_xpos[self._tcp_site].copy()

    def sensor(self, name: str) -> np.ndarray:
        adr, dim = self._sensor_index[name]
        return self.data.sensordata[adr:adr + dim].copy()

    @property
    def touch(self) -> tuple[float, float]:
        return float(self.sensor("touch_left")[0]), float(self.sensor("touch_right")[0])

    def is_grasping(self, threshold: float = 0.4) -> bool:
        left, right = self.touch
        return left > threshold and right > threshold

    def body_pos(self, name: str) -> np.ndarray:
        return self.data.xpos[self._id(mujoco.mjtObj.mjOBJ_BODY, name)].copy()

    def observation(self) -> dict:
        left, right = self.touch
        return {
            "time": round(float(self.data.time), 6),
            "arm_qpos": np.round(self.arm_qpos, 6).tolist(),
            "arm_qvel": np.round(self.arm_qvel, 6).tolist(),
            "arm_ctrl": np.round(self.data.ctrl[self._arm_act_ids], 6).tolist(),
            "gripper_width": round(self.gripper_width, 6),
            "gripper_ctrl": round(float(self.data.ctrl[self._finger_act_ids[0]]), 6),
            "tcp_pos": np.round(self.sensor("tcp_pos"), 6).tolist(),
            "tcp_quat": np.round(self.sensor("tcp_quat"), 6).tolist(),
            "tcp_linvel": np.round(self.sensor("tcp_linvel"), 6).tolist(),
            "wrist_force": np.round(self.sensor("wrist_force"), 5).tolist(),
            "wrist_torque": np.round(self.sensor("wrist_torque"), 5).tolist(),
            "touch": [round(left, 5), round(right, 5)],
            "palm_range": round(float(self.sensor("palm_range")[0]), 5),
        }

    # ------------------------------------------------------------------ control
    def n_steps(self, duration: float) -> int:
        return max(1, int(round(float(duration) / self.dt)))

    def set_arm_ctrl(self, q: Sequence[float]) -> None:
        self.data.ctrl[self._arm_act_ids] = np.clip(
            np.asarray(q, dtype=float), self.ik.lower, self.ik.upper)

    def set_gripper_ctrl(self, width: float) -> None:
        low, high = self.GRIPPER_LIMITS
        self.data.ctrl[self._finger_act_ids] = float(np.clip(width, low, high))

    def step(self, n: int = 1) -> None:
        for _ in range(int(n)):
            mujoco.mj_step(self.model, self.data)
            self.step_count += 1
            for hook in self.hooks:
                hook(self)

    def hold(self, duration: float) -> None:
        self.step(self.n_steps(duration))

    def move_joint(self, q_goal: Sequence[float], duration: float = 1.2) -> None:
        q0 = self.arm_qpos
        q1 = np.clip(np.asarray(q_goal, dtype=float), self.ik.lower, self.ik.upper)
        steps = self.n_steps(duration)
        for i in range(1, steps + 1):
            self.set_arm_ctrl(q0 + smoothstep(i / steps) * (q1 - q0))
            self.step(1)

    def move_to(self, position: Sequence[float], *, yaw: float | None = None,
                duration: float = 1.2, settle: float = 0.20, label: str = "move"):
        yaw = self.GRASP_YAW if yaw is None else float(yaw)
        solution = self.ik.solve(position, tool_down_quat(yaw), self.arm_qpos)
        if not solution.converged:
            print(f"[warn] {label} -> {np.round(position, 3).tolist()}: {solution.summary()}")
        self.move_joint(solution.qpos, duration)
        if settle > 0.0:
            self.hold(settle)
        return solution

    def go_home(self, duration: float = 1.4) -> None:
        self.move_joint(np.asarray(self.HOME_QPOS, dtype=float), duration)

    def actuate_gripper(self, width: float, duration: float = 0.5) -> None:
        start = float(self.data.ctrl[self._finger_act_ids[0]])
        steps = self.n_steps(duration)
        for i in range(1, steps + 1):
            self.set_gripper_ctrl(start + (i / steps) * (float(width) - start))
            self.step(1)

    def open_gripper(self, duration: float = 0.45) -> None:
        self.actuate_gripper(self.GRIPPER_OPEN, duration)

    def close_gripper(self, duration: float = 0.70) -> None:
        self.actuate_gripper(self.GRIPPER_GRASP, duration)

    # ------------------------------------------------------------- measurements
    def measure_wrist_load(self, settle: float = 0.35,
                           window: float = 0.45) -> tuple[float, float]:
        """Mean and standard deviation of |wrist force| after a short settle."""
        self.hold(settle)
        readings = []
        for _ in range(self.n_steps(window)):
            self.step(1)
            readings.append(float(np.linalg.norm(self.sensor("wrist_force"))))
        array = np.asarray(readings, dtype=float)
        return float(array.mean()), float(array.std())

    # -------------------------------------------------------------------- lamps
    def set_lamp(self, which: str, state: str) -> None:
        geom = "lamp_light" if which == "light" else "lamp_heavy"
        gid = self._id(mujoco.mjtObj.mjOBJ_GEOM, geom)
        self.model.geom_rgba[gid] = np.asarray(self.LAMP_COLOURS[state], dtype=np.float32)

    # ------------------------------------------------------------------ scoring
    def parcel_in_bin(self, parcel: str, bin_name: str, radius: float = 0.105) -> bool:
        parcel_pos = self.body_pos(parcel)
        bin_pos = self.body_pos(bin_name)
        planar = float(np.linalg.norm(parcel_pos[:2] - bin_pos[:2]))
        return planar < radius and parcel_pos[2] < bin_pos[2] + 0.10

    def parcel_slots(self) -> Iterable[tuple[str, np.ndarray]]:
        for name in self.PARCELS:
            yield name, self.body_pos(name)

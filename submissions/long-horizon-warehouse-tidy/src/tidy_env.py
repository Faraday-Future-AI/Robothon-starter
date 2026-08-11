"""MuJoCo environment wrapper for the Long-Horizon Warehouse Tidy task.

The class keeps three concerns apart:

* **simulation** - loading the MJCF scene, resetting it, optional domain
  randomisation of the parcel layout;
* **control** - Cartesian and joint-space motion primitives that always go
  through the position actuators (no state teleporting);
* **observation** - a structured trajectory log (states, actions, sensors,
  phase labels) plus optional offscreen rendering for the demo video.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kinematics import (ARM_JOINTS, ArmKinematics, quaternion_yaw,  # noqa: E402
                        top_down_orientation)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = PROJECT_ROOT / "assets" / "scene.xml"

GRIPPER_OPEN = 0.036
GRIPPER_CLOSED = 0.0
#: Elbow-up seed configuration; the wrist chain already points downwards here,
#: which keeps the IK solver in the branch we want.
SEED_QPOS = np.array([0.0, 0.55, 1.20, 1.39, 0.0, 0.0])
HOME_POSITION = np.array([0.34, 0.0, 0.34])
HOME_YAW = 0.0
BENCH_TOP_Z = 0.11
PARCEL_HALF_SIZE = 0.013
#: Sampling window on the bench used by the domain randomiser.
SPAWN_X = (0.31, 0.50)
SPAWN_Y = (-0.19, 0.19)


@dataclass(frozen=True)
class SortingJob:
    """One parcel that has to end up in one bin."""

    parcel: str
    bin_body: str
    label: str


DEFAULT_JOBS: Tuple[SortingJob, ...] = (
    SortingJob("parcel_red", "bin_red", "red"),
    SortingJob("parcel_green", "bin_green", "green"),
    SortingJob("parcel_blue", "bin_blue", "blue"),
)


class TidyEnv:
    """Position-controlled MuJoCo environment for the tidy-up cell."""

    def __init__(self, scene_path: Path = SCENE_PATH, control_hz: float = 50.0,
                 record_video: bool = False, camera: str = "overview",
                 width: int = 1280, height: int = 720, video_fps: float = 25.0,
                 log_trajectory: bool = True) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.data = mujoco.MjData(self.model)
        self.kin = ArmKinematics(self.model)

        self.control_hz = float(control_hz)
        self.steps_per_control = max(1, int(round(1.0 / (self.control_hz * self.model.opt.timestep))))
        self.arm_act_ids = np.asarray(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ARM_JOINTS], dtype=int)
        self.gripper_act_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")

        self._sensor_slices: Dict[str, slice] = {}
        for i in range(self.model.nsensor):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, i)
            adr = int(self.model.sensor_adr[i])
            self._sensor_slices[name] = slice(adr, adr + int(self.model.sensor_dim[i]))

        self.camera = camera
        self.log_trajectory = bool(log_trajectory)
        self.render_interval = max(1, int(round(self.control_hz / float(video_fps))))
        self.effective_fps = self.control_hz / self.render_interval
        self.renderer = mujoco.Renderer(self.model, height=height, width=width) if record_video else None

        self.trajectory: List[dict] = []
        self.frames: List[np.ndarray] = []
        self.phase = "init"
        self.q_cmd = SEED_QPOS.copy()
        self.grip_cmd = GRIPPER_OPEN
        self.rng = np.random.default_rng()
        self._control_index = 0
        self.reset()

    # --------------------------------------------------------------- lookups
    def body_id(self, name: str) -> int:
        body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body < 0:
            raise ValueError("unknown body: " + name)
        return body

    def body_position(self, name: str) -> np.ndarray:
        return self.data.xpos[self.body_id(name)].copy()

    def body_yaw(self, name: str) -> float:
        return quaternion_yaw(self.data.xquat[self.body_id(name)])

    def sensor(self, name: str) -> np.ndarray:
        return np.asarray(self.data.sensordata[self._sensor_slices[name]]).copy()

    def sensor_readings(self) -> Dict[str, List[float]]:
        return {name: [float(v) for v in self.data.sensordata[sl]]
                for name, sl in self._sensor_slices.items()}

    def jaw_touch(self) -> Tuple[float, float]:
        """Normal force reported by the two fingertip touch sensors (Newton)."""
        return float(self.sensor("left_pad_touch")[0]), float(self.sensor("right_pad_touch")[0])

    def ee_position(self) -> np.ndarray:
        return self.data.site_xpos[self.kin.site_id].copy()

    # ----------------------------------------------------------------- reset
    def reset(self, seed: Optional[int] = None, randomize: bool = False) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.rng = np.random.default_rng(seed)
        if randomize:
            self.scatter_parcels()

        q_home, pos_err, _ = self.kin.solve(SEED_QPOS, HOME_POSITION, top_down_orientation(HOME_YAW))
        if pos_err > 5.0e-3:
            raise RuntimeError("home pose unreachable, IK residual = " + str(round(pos_err, 5)) + " m")
        self.data.qpos[self.kin.qpos_ids] = q_home
        self.data.ctrl[self.arm_act_ids] = q_home
        self.data.ctrl[self.gripper_act_id] = GRIPPER_OPEN
        mujoco.mj_forward(self.model, self.data)

        self.q_cmd = q_home.copy()
        self.grip_cmd = GRIPPER_OPEN
        self.phase = "ready"
        self.trajectory.clear()
        self.frames.clear()
        self._control_index = 0
        self.settle(0.4)

    def set_free_body_pose(self, body: str, position: Sequence[float], yaw: float = 0.0) -> None:
        joint = int(self.model.body_jntadr[self.body_id(body)])
        qadr = int(self.model.jnt_qposadr[joint])
        vadr = int(self.model.jnt_dofadr[joint])
        self.data.qpos[qadr:qadr + 3] = np.asarray(position, dtype=float)
        self.data.qpos[qadr + 3:qadr + 7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
        self.data.qvel[vadr:vadr + 6] = 0.0

    def scatter_parcels(self, min_separation: float = 0.085, attempts: int = 200) -> None:
        """Domain randomisation: drop the parcels at random bench poses."""
        placed: List[np.ndarray] = []
        for job in DEFAULT_JOBS:
            xy = np.array([0.0, 0.0])
            for _ in range(attempts):
                xy = np.array([self.rng.uniform(*SPAWN_X), self.rng.uniform(*SPAWN_Y)])
                if all(float(np.linalg.norm(xy - other)) > min_separation for other in placed):
                    break
            placed.append(xy)
            height = BENCH_TOP_Z + PARCEL_HALF_SIZE + 0.002
            yaw = float(self.rng.uniform(-np.pi / 4.0, np.pi / 4.0))
            self.set_free_body_pose(job.parcel, [xy[0], xy[1], height], yaw)

    # --------------------------------------------------------------- control
    def apply_control(self, q_target: Optional[Sequence[float]] = None,
                      grip_target: Optional[float] = None) -> None:
        """Push one control packet to the actuators and advance the physics."""
        if q_target is not None:
            self.q_cmd = np.clip(np.asarray(q_target, dtype=float), self.kin.lower, self.kin.upper)
        if grip_target is not None:
            self.grip_cmd = float(np.clip(grip_target, GRIPPER_CLOSED, GRIPPER_OPEN))
        self.data.ctrl[self.arm_act_ids] = self.q_cmd
        self.data.ctrl[self.gripper_act_id] = self.grip_cmd
        for _ in range(self.steps_per_control):
            mujoco.mj_step(self.model, self.data)
        self._control_index += 1
        if self.log_trajectory:
            self._log_sample()
        if self.renderer is not None and self._control_index % self.render_interval == 0:
            self.renderer.update_scene(self.data, camera=self.camera)
            self.frames.append(self.renderer.render())

    def move_to_joint(self, q_goal: Sequence[float], duration: float = 1.5,
                      grip_target: Optional[float] = None) -> None:
        """Smoothstep joint interpolation: zero velocity at both ends."""
        q_start = self.q_cmd.copy()
        q_goal = np.asarray(q_goal, dtype=float)
        steps = max(1, int(round(duration * self.control_hz)))
        for i in range(1, steps + 1):
            s = i / steps
            alpha = 3.0 * s * s - 2.0 * s * s * s
            self.apply_control(q_start + alpha * (q_goal - q_start), grip_target)

    def move_to_pose(self, position: Sequence[float], yaw: float = 0.0, duration: float = 1.5,
                     grip_target: Optional[float] = None) -> Tuple[float, float]:
        """Solve IK for a top-down pose and drive the arm there."""
        q_goal, pos_err, rot_err = self.kin.solve(self.q_cmd, position, top_down_orientation(yaw))
        self.move_to_joint(q_goal, duration=duration, grip_target=grip_target)
        return pos_err, rot_err

    def set_gripper(self, opening: float, duration: float = 0.5) -> None:
        start = self.grip_cmd
        steps = max(1, int(round(duration * self.control_hz)))
        for i in range(1, steps + 1):
            self.apply_control(None, start + (i / steps) * (opening - start))

    def settle(self, duration: float = 0.5) -> None:
        for _ in range(max(1, int(round(duration * self.control_hz)))):
            self.apply_control()

    # ------------------------------------------------------------- scoring
    def parcel_in_bin(self, job: SortingJob, tolerance: float = 0.069,
                      max_height: float = 0.065) -> bool:
        parcel = self.body_position(job.parcel)
        target = self.body_position(job.bin_body)
        inside = bool(np.all(np.abs(parcel[:2] - target[:2]) < tolerance))
        return inside and bool(parcel[2] < max_height)

    # ------------------------------------------------------------- logging
    def _log_sample(self) -> None:
        left, right = self.jaw_touch()
        self.trajectory.append({
            "time": round(float(self.data.time), 5),
            "phase": self.phase,
            "qpos": [round(float(v), 6) for v in self.data.qpos[self.kin.qpos_ids]],
            "qvel": [round(float(v), 6) for v in self.data.qvel[self.kin.dof_ids]],
            "action": [round(float(v), 6) for v in self.q_cmd] + [round(float(self.grip_cmd), 6)],
            "ee_position": [round(float(v), 6) for v in self.sensor("ee_pos")],
            "ee_quaternion": [round(float(v), 6) for v in self.sensor("ee_quat")],
            "jaw_opening": round(float(self.sensor("jaw_opening")[0]), 6),
            "jaw_touch": [round(left, 4), round(right, 4)],
            "wrist_force": [round(float(v), 4) for v in self.sensor("wrist_force")],
            "parcels": {job.label: [round(float(v), 6) for v in self.body_position(job.parcel)]
                        for job in DEFAULT_JOBS},
        })

    def save_trajectory(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for sample in self.trajectory:
                handle.write(json.dumps(sample) + chr(10))
        return path

    def save_video(self, path: Path, fps: Optional[float] = None) -> Path:
        if not self.frames:
            raise RuntimeError("no frames captured - construct TidyEnv(record_video=True)")
        import imageio.v2 as imageio

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(path, self.frames, fps=float(fps or self.effective_fps),
                        macro_block_size=None)
        return path

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

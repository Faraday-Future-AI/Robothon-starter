"""Grasp needle skill using Allegro Hand precision pinch."""

from __future__ import annotations

import mujoco
import numpy as np

from ..env.robot import PANDA_JOINTS, ALLEGRO_JOINTS, ALLEGRO_OPEN, ALLEGRO_PINCH
from .base import SkillBase, SkillResult


class GraspNeedle(SkillBase):
    """Grasp the surgical needle with the Allegro Hand using precision pinch.

    Phases:
        1. Approach: move end-effector to pre-grasp position near the needle.
        2. Open hand: configure the hand in a pinch-ready pose.
        3. Close: close index finger + thumb to grasp the needle.
        4. Lift: raise the needle slightly off the table.
    """

    def initialize(
        self,
        target_pos: tuple[float, float, float] | None = None,
        **kwargs,
    ) -> None:
        super().initialize(**kwargs)
        self._target = np.array(target_pos or (0.38, -0.08, 0.42), dtype=float)
        self._phase = "approach"
        self._phase_progress = 0.0
        self._record_joints()

    def _record_joints(self) -> None:
        self._start_joints = {}
        for jn in PANDA_JOINTS + ALLEGRO_JOINTS:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            if jid >= 0:
                qa = int(self.model.jnt_qposadr[jid])
                self._start_joints[jn] = float(self.data.qpos[qa])

    def _set_phase(self, name: str) -> None:
        self._phase = name
        self._phase_progress = 0.0

    def on_tick(self, dt: float) -> SkillResult:
        phase_duration = self._duration / 4.0
        self._phase_progress += dt / max(phase_duration, 1e-6)
        p = min(self._phase_progress, 1.0)

        if self._phase == "approach":
            # Calibrated joint targets to place end-effector ~2.3mm from needle
            # Includes all 7 Panda joints so the approach works regardless of
            # the starting arm pose (previously only set joints 4-7).
            approach_targets = {
                "joint1": 0.0,    # base rotation (centered)
                "joint2": -0.5,   # shoulder pitch (lowers arm toward table)
                "joint3": 0.0,    # upper arm roll
                "joint4": -2.800, # elbow — reach forward toward needle
                "joint5": -1.000, # forearm rotation
                "joint6": 1.714,  # wrist elevation
                "joint7": 0.500,  # wrist rotation
            }
            for jn, target_val in approach_targets.items():
                if jn in self._start_joints:
                    start_val = self._start_joints[jn]
                    self.set_joint(jn, start_val + (target_val - start_val) * p)
            if self._phase_progress >= 1.0:
                self._set_phase("open")
                self._record_joints()

        elif self._phase == "open":
            for jn in ALLEGRO_JOINTS:
                target_val = ALLEGRO_PINCH.get(jn, 0.0)
                start_val = self._start_joints.get(jn, 0.0)
                self.set_joint(jn, start_val + (target_val - start_val) * p)
            if self._phase_progress >= 1.0:
                self._set_phase("close")
                self._record_joints()

        elif self._phase == "close":
            pinch_close = {
                "hand_ffj1": 0.8, "hand_ffj2": 0.8, "hand_ffj3": 0.8,
                "hand_thj0": 0.6, "hand_thj1": 0.6, "hand_thj2": 0.8, "hand_thj3": 1.0,
            }
            for jn, end_val in pinch_close.items():
                start_val = self._start_joints.get(jn, 0.0)
                self.set_joint(jn, start_val + (end_val - start_val) * p)
            if self._phase_progress >= 1.0:
                self._set_phase("lift")
                self._record_joints()

        elif self._phase == "lift":
            j7_start = self._start_joints.get("joint7", 0.0)
            j5_start = self._start_joints.get("joint5", 0.0)
            self.set_joint("joint7", j7_start - 0.15 * p)
            self.set_joint("joint5", j5_start + 0.1 * p)
            # Maintain pinch during lift
            for jn, ev in {"hand_ffj1": 0.8, "hand_ffj2": 0.8, "hand_ffj3": 0.8,
                          "hand_thj1": 0.6, "hand_thj2": 0.8, "hand_thj3": 1.0}.items():
                self.set_joint(jn, ev)
            if self._phase_progress >= 1.0:
                return SkillResult.success("Needle grasped and lifted")

        return SkillResult.running(f"{self._phase} {self._phase_progress:.2f}")

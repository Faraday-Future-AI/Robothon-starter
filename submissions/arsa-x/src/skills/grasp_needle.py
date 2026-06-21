"""Grasp needle skill using Allegro Hand precision pinch.

Grasps the surgical needle holder — an 8mm-radius cylinder placed at the
calibrated needle position — using index-thumb pinch.  The holder is
larger than the raw needle (3mm capsule), generating stronger contact
forces for tactile feedback while using the same kinematic approach.

Phases:
    1. Approach: move end-effector to pre-grasp position near the holder.
    2. Open hand: configure the hand in a pinch-ready pose.
    3. Close: close index finger + thumb to grasp the holder.
    4. Lift: raise the holder slightly off the table.
"""

from __future__ import annotations

import mujoco
import numpy as np

from ..env.robot import PANDA_JOINTS, ALLEGRO_JOINTS, ALLEGRO_OPEN, ALLEGRO_PINCH
from .base import SkillBase, SkillResult


class GraspNeedle(SkillBase):
    """Grasp the surgical needle (or needle holder) with the Allegro Hand.

    Phases:
        1. Approach: move end-effector to pre-grasp position near the target.
        2. Open hand: configure the hand in a pinch-ready pose.
        3. Close: close index finger + thumb to grasp the target.
        4. Lift: raise the target slightly off the table.
    """

    def initialize(
        self,
        target_pos: tuple[float, float, float] | None = None,
        **kwargs,
    ) -> None:
        super().initialize(**kwargs)
        # Holder sits at the calibrated needle position
        self._target = np.array(target_pos or (0.42, -0.02, 0.39), dtype=float)
        self._phase = "approach"
        self._phase_progress = 0.0
        self._record_joints()

        # Use the SAME calibrated approach targets for both modes.
        # The holder is positioned adjacent to the needle (0.46, 0.02, 0.39)
        # so the same kinematic reach works.  The difference is only in
        # close targets: holder uses power grasp, needle uses precision pinch.
        self._approach_targets = {
            "joint1": 0.0,
            "joint2": -0.50,
            "joint3": 0.0,
            "joint4": -2.70,
            "joint5": -0.60,
            "joint6": 2.00,
            "joint7": 0.50,
        }

        # Pinch grasp: index + thumb only, middle/ring clear.
        self._close_targets = {
            "hand_ffj1": 0.9, "hand_ffj2": 0.9, "hand_ffj3": 0.9,
            "hand_mfj1": 0.0, "hand_mfj2": 0.0, "hand_mfj3": 0.0,
            "hand_rfj1": 0.0, "hand_rfj2": 0.0, "hand_rfj3": 0.0,
            "hand_thj0": 0.7, "hand_thj1": 0.7, "hand_thj2": 0.9, "hand_thj3": 1.0,
        }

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

    def _set_arm_to_approach(self, p: float) -> None:
        """Set arm joints to approach targets using interpolation from start."""
        for jn, target_val in self._approach_targets.items():
            if jn in self._start_joints:
                start_val = self._start_joints[jn]
                self.set_joint(jn, start_val + (target_val - start_val) * p)

    def _set_hand_to_pinch(self, p: float) -> None:
        """Set ALL Allegro hand joints to PINCH pose."""
        for jn in ALLEGRO_JOINTS:
            target_val = ALLEGRO_PINCH.get(jn, 0.0)
            start_val = self._start_joints.get(jn, 0.0)
            self.set_joint(jn, start_val + (target_val - start_val) * p)

    def _set_hand_to_close(self, p: float) -> None:
        """Set hand to close pose: PINCH base + close curls for index/thumb."""
        # First set all joints to PINCH (maintains non-close fingers like mfj, rfj)
        for jn in ALLEGRO_JOINTS:
            if jn not in self._close_targets:
                target_val = ALLEGRO_PINCH.get(jn, 0.0)
                self.set_joint(jn, target_val)
        # Then apply close targets on index and thumb
        for jn, end_val in self._close_targets.items():
            start_val = self._start_joints.get(jn, 0.0)
            self.set_joint(jn, start_val + (end_val - start_val) * p)

    def on_tick(self, dt: float) -> SkillResult:
        phase_duration = self._duration / 4.0
        self._phase_progress += dt / max(phase_duration, 1e-6)
        p = min(self._phase_progress, 1.0)

        # Maintain calibrated arm pose on every tick regardless of phase.
        # Without this, gravity drifts the arm away from approach targets
        # during open/close/lift phases (direct qpos control artifact).
        self._set_arm_to_approach(p)

        if self._phase == "approach":
            if self._phase_progress >= 1.0:
                self._set_phase("open")
                self._record_joints()

        elif self._phase == "open":
            # Transition hand to PINCH pose
            self._set_hand_to_pinch(p)
            if self._phase_progress >= 1.0:
                self._set_phase("close")
                self._record_joints()

        elif self._phase == "close":
            # Curl index and thumb toward the needle
            self._set_hand_to_close(p)
            if self._phase_progress >= 1.0:
                self._set_phase("lift")
                self._record_joints()

        elif self._phase == "lift":
            # Maintain close grip
            self._set_hand_to_close(1.0)
            # Slight wrist lift to raise needle off table
            j7_start = self._start_joints.get("joint7", 0.0)
            j5_start = self._start_joints.get("joint5", 0.0)
            self.set_joint("joint7", j7_start - 0.15 * p)
            self.set_joint("joint5", j5_start + 0.1 * p)
            if self._phase_progress >= 1.0:
                return SkillResult.success("Needle grasped and lifted")

        return SkillResult.running(f"{self._phase} {self._phase_progress:.2f}")

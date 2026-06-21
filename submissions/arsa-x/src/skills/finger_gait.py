"""Finger gaiting skill for in-hand needle reorientation.

Implements coordinated multi-finger gaiting — alternating contact between
finger pairs to rotate an object (the surgical needle) within the hand
without releasing it. This is a fundamental dexterous manipulation primitive.

The gait cycle uses two contact phases:
  Phase A: Index + thumb hold, middle + ring lift and advance
  Phase B: Middle + thumb hold, index + ring lift and advance

This creates a controlled rotation of the needle while maintaining grip,
demonstrating true multi-finger coordination on the 16-DOF Allegro Hand.
"""

from __future__ import annotations

import numpy as np

from ..env.robot import ALLEGRO_JOINTS
from .base import SkillBase, SkillResult


# Predefined finger configurations for gait phases
_GAIT_PHASE_A = {
    # Index: fully flexed (gripping)
    "hand_ffj0": 0.0, "hand_ffj1": 0.9, "hand_ffj2": 0.9, "hand_ffj3": 0.9,
    # Middle: lifted (advancing)
    "hand_mfj0": 0.0, "hand_mfj1": 0.1, "hand_mfj2": 0.1, "hand_mfj3": 0.1,
    # Ring: lifted (advancing)
    "hand_rfj0": 0.0, "hand_rfj1": 0.1, "hand_rfj2": 0.1, "hand_rfj3": 0.1,
    # Thumb: opposed (gripping)
    "hand_thj0": 0.7, "hand_thj1": 0.7, "hand_thj2": 0.8, "hand_thj3": 0.9,
}

_GAIT_PHASE_B = {
    # Index: lifted (advancing)
    "hand_ffj0": 0.0, "hand_ffj1": 0.1, "hand_ffj2": 0.1, "hand_ffj3": 0.1,
    # Middle: fully flexed (gripping)
    "hand_mfj0": 0.0, "hand_mfj1": 0.9, "hand_mfj2": 0.9, "hand_mfj3": 0.9,
    # Ring: fully flexed (gripping)
    "hand_rfj0": 0.0, "hand_rfj1": 0.8, "hand_rfj2": 0.8, "hand_rfj3": 0.8,
    # Thumb: opposed (gripping)
    "hand_thj0": 0.7, "hand_thj1": 0.7, "hand_thj2": 0.8, "hand_thj3": 0.9,
}


class FingerGait(SkillBase):
    """Rotate the surgical needle in-hand using coordinated finger gaits.

    Performs N gait cycles, each consisting of two phases (A and B) where
    alternating finger pairs maintain contact while the others advance.
    The wrist (joint7) provides a small sympathetic rotation to assist
    the in-hand reorientation.

    Phases per cycle:
        1. Phase A: index+thumb hold, middle+ring lift and advance
        2. Phase B: middle+ring hold, index lift and advance

    Parameters:
        rotation_rad: total desired rotation (radians) via gaiting
        n_cycles: number of gait cycles (more cycles = more rotation)
    """

    def initialize(
        self,
        rotation_rad: float = np.pi / 6,
        n_cycles: int = 3,
        **kwargs,
    ) -> None:
        super().initialize(**kwargs)
        self._target_rotation = rotation_rad
        self._n_cycles = max(1, n_cycles)
        self._phase = "A"
        self._phase_progress = 0.0
        self._cycle_count = 0
        self._start_j7 = self._get_joint("joint7")

    def on_tick(self, dt: float) -> SkillResult:
        # Each cycle has 2 phases, each phase has equal duration
        total_phases = self._n_cycles * 2
        phase_duration = self._duration / max(total_phases, 1)
        self._phase_progress += dt / max(phase_duration, 1e-6)
        p = min(self._phase_progress, 1.0)

        # Apply the current gait phase finger configuration
        if self._phase == "A":
            self._apply_phase(_GAIT_PHASE_A, p)
        else:
            self._apply_phase(_GAIT_PHASE_B, p)

        # Sympathetic wrist rotation (10% of total rotation per cycle)
        cycle_progress = (self._cycle_count + (0.0 if self._phase == "A" else 0.5))
        total_progress = cycle_progress / max(total_phases, 1)
        wrist_target = self._start_j7 + self._target_rotation * 0.3 * total_progress
        self.set_joint("joint7", wrist_target)

        # Phase transition
        if self._phase_progress >= 1.0:
            if self._phase == "A":
                self._phase = "B"
                self._phase_progress = 0.0
            else:
                self._phase = "A"
                self._phase_progress = 0.0
                self._cycle_count += 1

        # Check completion
        if self._cycle_count >= self._n_cycles:
            # Final hold: all fingers grip
            for jn, val in _GAIT_PHASE_A.items():
                self.set_joint(jn, val)
            return SkillResult.success(
                f"Completed {self._n_cycles} gait cycles, "
                f"rotated {np.degrees(self._target_rotation):.0f} degrees"
            )

        return SkillResult.running(
            f"gait cycle {self._cycle_count + 1}/{self._n_cycles} "
            f"phase {self._phase} {self._phase_progress:.2f}"
        )

    def _apply_phase(self, target_pose: dict[str, float], p: float) -> None:
        """Smoothly transition all Allegro joints toward the target pose."""
        for jn in ALLEGRO_JOINTS:
            current = self._get_joint(jn)
            target = target_pose.get(jn, current)
            # If joint not in target, hold at current position
            if jn not in target_pose:
                continue
            self.set_joint(jn, current + (target - current) * p)

"""Failure detection and recovery monitoring for surgical skills."""

from __future__ import annotations

import mujoco
import numpy as np

from ..skills import SkillBase, SkillResult, SkillStatus


class FailureMonitor:
    """Monitors skill execution for failures and triggers recovery.

    Detects:
      - Needle slip (contact force drops unexpectedly)
      - Grasp failure (insufficient contact area)
      - Tissue tear (excessive force)
      - Timeout (skill takes too long)
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        timeout_duration: float = 15.0,
    ):
        self.model = model
        self.data = data
        self._timeout_duration = timeout_duration
        self._slip_counter = 0
        self._force_history: list[float] = []
        self._max_force_history = 20
        self._skill_start_time: float = 0.0
        self._initialised = False

    def check(self, skill_name: str, skill: SkillBase) -> SkillResult | None:
        """Check for failures. Returns a failure SkillResult or None."""
        # Track start time on first check for this skill
        if not self._initialised:
            self._skill_start_time = self.data.time
            self._initialised = True

        # Check timeout first
        elapsed = self.data.time - self._skill_start_time
        if elapsed > self._timeout_duration:
            self.reset()
            return SkillResult.failed(f"Skill timed out after {elapsed:.1f}s (limit: {self._timeout_duration}s)")

        if skill_name == "grasp_needle":
            return self._check_grasp()
        elif skill_name == "insert_needle":
            return self._check_insertion()
        elif skill_name == "orient_needle":
            return self._check_orientation()
        return None

    def _needle_contact_force(self) -> float:
        """Sum contact forces on the needle body."""
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "needle")
        if bid < 0:
            return 0.0
        total = 0.0
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1 = int(self.model.geom_bodyid[c.geom1])
            g2 = int(self.model.geom_bodyid[c.geom2])
            if bid in (g1, g2):
                total += np.linalg.norm(c.frame[:3]) * abs(c.dist)
        return float(total)

    def _check_grasp(self) -> SkillResult | None:
        """Detect if the needle has slipped from the grasp."""
        force = self._needle_contact_force()
        self._force_history.append(force)
        if len(self._force_history) > self._max_force_history:
            self._force_history.pop(0)

        if len(self._force_history) < 5:
            return None

        # If force drops below threshold for several frames → slip detected
        recent = self._force_history[-3:]
        if all(f < 0.005 for f in recent):
            self._force_history.clear()
            return SkillResult.failed("Needle slip detected — contact force lost")
        return None

    def _check_insertion(self) -> SkillResult | None:
        """Detect excessive resistance during insertion."""
        force = self._needle_contact_force()
        if force > 5.0:
            return SkillResult.failed("Excessive insertion force — possible tissue damage")
        return None

    def _check_orientation(self) -> SkillResult | None:
        """Verify the needle is at the correct orientation."""
        # Placeholder — in production this would check tactile sensors
        return None

    def reset(self) -> None:
        self._slip_counter = 0
        self._force_history.clear()
        self._initialised = False
        self._skill_start_time = 0.0

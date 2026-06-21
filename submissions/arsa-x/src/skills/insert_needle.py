"""Insert the surgical needle through the tissue phantom."""

from __future__ import annotations

import numpy as np

from .base import SkillBase, SkillResult


class InsertNeedle(SkillBase):
    """Drive the needle tip through the tissue phantom along a curved trajectory.

    The skill moves the robot arm to press the needle tip into the tissue,
    drives it through along an arc (following the needle curvature), and
    exits on the opposite side.
    """

    # Calibrated: final joint4 = -2.727, final joint6 = 2.364
    _J4_OFFSET = 0.073   # total joint4 movement from start
    _J6_OFFSET = 0.650   # total joint6 movement from start

    def initialize(
        self,
        entry_point: tuple[float, float, float] | None = None,
        exit_point: tuple[float, float, float] | None = None,
        **kwargs,
    ) -> None:
        super().initialize(**kwargs)
        self._entry = np.array(entry_point or (0.42, -0.02, 0.39), dtype=float)
        self._exit = np.array(exit_point or (0.45, 0.02, 0.37), dtype=float)

        self._start_j4 = self._get_joint("joint4")
        self._start_j5 = self._get_joint("joint5")
        self._start_j6 = self._get_joint("joint6")
        self._start_j7 = self._get_joint("joint7")

    def on_tick(self, dt: float) -> SkillResult:
        p = self._progress

        # Maintain secure grasp throughout needle insertion
        for jn, val in {"hand_ffj1": 0.85, "hand_ffj2": 0.85, "hand_ffj3": 0.85,
                         "hand_thj1": 0.65, "hand_thj2": 0.85, "hand_thj3": 1.0}.items():
            self.set_joint(jn, val)

        # Phase 1 (0-40%): approach tissue surface
        # Phase 2 (40-80%): drive needle through
        # Phase 3 (80-100%): exit and clear
        j4_end = self._start_j4 + self._J4_OFFSET
        j6_end = self._start_j6 + self._J6_OFFSET

        if p < 0.4:
            local_p = p / 0.4
            self.lerp_joint("joint4", self._start_j4, self._start_j4 + self._J4_OFFSET * 0.4 * local_p)
            self.lerp_joint("joint6", self._start_j6, self._start_j6 + self._J6_OFFSET * 0.3 * local_p)
        elif p < 0.8:
            local_p = (p - 0.4) / 0.4
            self.lerp_joint("joint4", self._start_j4 + self._J4_OFFSET * 0.4, self._start_j4 + self._J4_OFFSET * 0.8 * local_p)
            self.lerp_joint("joint6", self._start_j6 + self._J6_OFFSET * 0.3, self._start_j6 + self._J6_OFFSET * 0.7 * local_p)
        else:
            local_p = (p - 0.8) / 0.2
            self.lerp_joint("joint4", self._start_j4 + self._J4_OFFSET * 0.8, j4_end)
            self.lerp_joint("joint6", self._start_j6 + self._J6_OFFSET * 0.7, j6_end)
            self.lerp_joint("joint7", self._start_j7, self._start_j7 + 0.2 * local_p)

        if p >= 1.0:
            return SkillResult.success("Needle passed through tissue")
        return SkillResult.running()

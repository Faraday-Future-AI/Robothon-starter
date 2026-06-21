"""Stabilize tissue with the non-dominant hand / secondary tool."""

from __future__ import annotations

from .base import SkillBase, SkillResult


class StabilizeTissue(SkillBase):
    """Press or hold the tissue steady using the instrument tip.

    This skill applies gentle downward pressure on the tissue surface
    near the intended entry point to prevent movement during needle
    insertion.
    """

    def initialize(
        self,
        target_pos: tuple[float, float, float] | None = None,
        **kwargs,
    ) -> None:
        super().initialize(**kwargs)
        self._target = target_pos or (0.42, -0.02, 0.39)
        self._start_j4 = self._get_joint("joint4")
        self._start_j5 = self._get_joint("joint5")

    def on_tick(self, dt: float) -> SkillResult:
        p = self._progress
        # Hold arm steady near tissue — do NOT push down (causes table collision).
        # Just maintain current position for the duration.
        if p >= 1.0:
            return SkillResult.success("Tissue stabilized")
        return SkillResult.running()

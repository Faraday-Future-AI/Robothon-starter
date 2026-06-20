"""Release the grasped object by opening the Allegro Hand."""

from __future__ import annotations

from .base import SkillBase, SkillResult
from ..env.robot import ALLEGRO_OPEN


class ReleaseObject(SkillBase):
    """Open the hand to release the currently grasped object."""

    def initialize(self, **kwargs) -> None:
        super().initialize(**kwargs)

    def on_tick(self, dt: float) -> SkillResult:
        p = self._progress
        for jn, target in ALLEGRO_OPEN.items():
            start = self._get_joint(jn)
            self.lerp_joint(jn, start, start + (target - start) * p)
        if p >= 1.0:
            return SkillResult.success("Object released")
        return SkillResult.running()

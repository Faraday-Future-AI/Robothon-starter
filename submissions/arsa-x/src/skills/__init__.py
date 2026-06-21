from .base import SkillBase, SkillResult, SkillStatus
from .grasp_needle import GraspNeedle
from .orient_needle import OrientNeedle
from .insert_needle import InsertNeedle
from .pull_suture import PullSuture
from .tie_knot import TieKnot
from .regrasp_needle import RegraspNeedle
from .stabilize_tissue import StabilizeTissue
from .release_object import ReleaseObject
from .finger_gait import FingerGait

SKILL_REGISTRY = {
    "grasp_needle": GraspNeedle,
    "orient_needle": OrientNeedle,
    "insert_needle": InsertNeedle,
    "pull_suture": PullSuture,
    "tie_knot": TieKnot,
    "regrasp_needle": RegraspNeedle,
    "stabilize_tissue": StabilizeTissue,
    "release_object": ReleaseObject,
    "finger_gait": FingerGait,
}


def get_skill(name: str) -> type[SkillBase]:
    """Look up a skill class by registry name."""
    if name not in SKILL_REGISTRY:
        raise KeyError(f"Unknown skill: {name!r}. Available: {list(SKILL_REGISTRY)}")
    return SKILL_REGISTRY[name]


__all__ = [
    "SkillBase", "SkillResult", "SkillStatus",
    "GraspNeedle", "OrientNeedle", "InsertNeedle",
    "PullSuture", "TieKnot", "RegraspNeedle",
    "StabilizeTissue", "ReleaseObject", "FingerGait",
    "SKILL_REGISTRY", "get_skill",
]

"""Agentic task planner for surgical procedure decomposition.

Decomposes a high-level surgical goal into an ordered sequence of
parameterised skills, with validation and dynamic replanning.
"""

from __future__ import annotations

from ..skills import (
    GraspNeedle, OrientNeedle, InsertNeedle, PullSuture,
    TieKnot, RegraspNeedle, StabilizeTissue, ReleaseObject, FingerGait,
    SkillBase, SkillResult, SkillStatus,
)


# Predefined skill sequences for known surgical procedures.
SUTURE_WORKFLOW = [
    ("stabilize_tissue", {"target_pos": (0.45, -0.02, 0.38)}),
    ("grasp_needle", {"target_pos": (0.38, -0.08, 0.48)}),
    ("orient_needle", {"target_angle_deg": 45.0}),
    ("insert_needle", {}),
    ("pull_suture", {"pull_distance": 0.04}),
    ("regrasp_needle", {}),
    ("tie_knot", {}),
]

DOUBLE_SUTURE_WORKFLOW = [
    ("stabilize_tissue", {"target_pos": (0.45, -0.02, 0.38)}),
    ("grasp_needle", {"target_pos": (0.38, -0.08, 0.48)}),
    ("orient_needle", {"target_angle_deg": 45.0}),
    ("insert_needle", {}),
    ("pull_suture", {"pull_distance": 0.04}),
    # Second pass
    ("orient_needle", {"target_angle_deg": 30.0}),
    ("insert_needle", {}),
    ("pull_suture", {"pull_distance": 0.04}),
    ("tie_knot", {}),
]

# --- Mattress (horizontal) suture: two needle passes side-by-side ---
MATTRESS_SUTURE_WORKFLOW = [
    ("stabilize_tissue", {"target_pos": (0.45, -0.02, 0.38)}),
    ("grasp_needle", {"target_pos": (0.38, -0.08, 0.48)}),
    ("orient_needle", {"target_angle_deg": 45.0}),
    ("insert_needle", {}),
    ("pull_suture", {"pull_distance": 0.04}),
    # Lateral reposition for second bite
    ("regrasp_needle", {}),
    ("orient_needle", {"target_angle_deg": 35.0}),
    ("insert_needle", {}),
    ("pull_suture", {"pull_distance": 0.04}),
    ("regrasp_needle", {}),
    ("tie_knot", {}),
]

# --- Figure-eight suture: two passes at opposing angles ---
FIGURE_EIGHT_WORKFLOW = [
    ("stabilize_tissue", {"target_pos": (0.45, -0.02, 0.38)}),
    ("grasp_needle", {"target_pos": (0.38, -0.08, 0.48)}),
    ("orient_needle", {"target_angle_deg": 50.0}),
    ("insert_needle", {}),
    ("pull_suture", {"pull_distance": 0.04}),
    ("regrasp_needle", {}),
    # Reverse angle for figure-eight pattern
    ("orient_needle", {"target_angle_deg": -40.0}),
    ("insert_needle", {}),
    ("pull_suture", {"pull_distance": 0.04}),
    ("regrasp_needle", {}),
    ("tie_knot", {}),
]

# --- Running (continuous) suture: multiple bites before tying ---
RUNNING_SUTURE_WORKFLOW = [
    ("stabilize_tissue", {"target_pos": (0.45, -0.02, 0.38)}),
    ("grasp_needle", {"target_pos": (0.38, -0.08, 0.48)}),
    # Bite 1
    ("orient_needle", {"target_angle_deg": 40.0}),
    ("insert_needle", {}),
    ("pull_suture", {"pull_distance": 0.03}),
    # Bite 2
    ("orient_needle", {"target_angle_deg": 35.0}),
    ("insert_needle", {}),
    ("pull_suture", {"pull_distance": 0.03}),
    # Bite 3
    ("orient_needle", {"target_angle_deg": 30.0}),
    ("insert_needle", {}),
    ("pull_suture", {"pull_distance": 0.03}),
    ("regrasp_needle", {}),
    ("tie_knot", {}),
]

SKILL_MAP = {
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


class SurgicalPlanner:
    """Decomposes surgical goals into skill sequences and manages execution."""

    def __init__(self):
        self._plan: list[tuple[str, dict]] = []
        self._current_step = 0
        self._history: list[dict] = []

    # ---- predefined procedures -----------------------------------------------

    def plan_interrupted_suture(self) -> list[tuple[str, dict]]:
        """Plan a single interrupted suture placement."""
        self._plan = list(SUTURE_WORKFLOW)
        self._current_step = 0
        return self._plan

    def plan_double_suture(self) -> list[tuple[str, dict]]:
        """Plan two consecutive interrupted sutures."""
        self._plan = list(DOUBLE_SUTURE_WORKFLOW)
        self._current_step = 0
        return self._plan

    def plan_mattress_suture(self) -> list[tuple[str, dict]]:
        """Plan a horizontal mattress suture (two-bite technique)."""
        self._plan = list(MATTRESS_SUTURE_WORKFLOW)
        self._current_step = 0
        return self._plan

    def plan_figure_eight(self) -> list[tuple[str, dict]]:
        """Plan a figure-eight suture."""
        self._plan = list(FIGURE_EIGHT_WORKFLOW)
        self._current_step = 0
        return self._plan

    def plan_running_suture(self) -> list[tuple[str, dict]]:
        """Plan a running (continuous) suture with three bites."""
        self._plan = list(RUNNING_SUTURE_WORKFLOW)
        self._current_step = 0
        return self._plan

    def plan_from_goal(self, goal: str) -> list[tuple[str, dict]]:
        """Plan from a natural-language surgical goal.

        This is a structured mapping; in a full system this would call
        an LLM for task decomposition.  Here we use keyword matching
        to demonstrate the architecture.  Supports 4 suture patterns:
          - interrupted (default single suture)
          - double (two interrupted sutures)
          - mattress (horizontal mattress suture)
          - figure-eight
          - running (continuous suture)
        """
        goal_lower = goal.lower()
        if "figure" in goal_lower or "eight" in goal_lower:
            return self.plan_figure_eight()
        if "running" in goal_lower or "continuous" in goal_lower:
            return self.plan_running_suture()
        if "mattress" in goal_lower:
            return self.plan_mattress_suture()
        if "double" in goal_lower or "two" in goal_lower:
            return self.plan_double_suture()
        if "knot" in goal_lower or "suture" in goal_lower or "interrupted" in goal_lower:
            return self.plan_interrupted_suture()
        # Default to basic suture
        return self.plan_interrupted_suture()

    # ---- plan management -----------------------------------------------------

    @property
    def current_step(self) -> int:
        return self._current_step

    @property
    def total_steps(self) -> int:
        return len(self._plan)

    @property
    def plan(self) -> list[tuple[str, dict]]:
        return list(self._plan)

    def next_skill(self) -> tuple[str, dict] | None:
        """Return the next skill name and params, or None if complete."""
        if self._current_step >= len(self._plan):
            return None
        step = self._plan[self._current_step]
        self._current_step += 1
        return step

    def peek_next(self) -> tuple[str, dict] | None:
        if self._current_step >= len(self._plan):
            return None
        return self._plan[self._current_step]

    def get_progress(self) -> dict:
        return {
            "step": self._current_step,
            "total": self.total_steps,
            "plan": self._plan,
            "history": self._history,
        }

    def record_result(self, skill_name: str, result: SkillResult) -> None:
        self._history.append({
            "skill": skill_name,
            "status": result.status.name,
            "message": result.message,
        })

    def replan(self, failed_skill: str, result: SkillResult) -> list[tuple[str, dict]]:
        """Replan after a failure — insert a regrasp and retry the step."""
        if failed_skill == "grasp_needle":
            self._plan.insert(self._current_step, ("regrasp_needle", {}))
        elif failed_skill == "insert_needle":
            self._plan.insert(self._current_step, ("stabilize_tissue", {"target_pos": (0.45, -0.02, 0.38)}))
        # Add a retry of the failed skill
        self._plan.insert(self._current_step + 1, (failed_skill, {}))
        return self._plan

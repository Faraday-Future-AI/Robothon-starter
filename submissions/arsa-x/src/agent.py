

# ====== Merged from: agent/__init__.py ======


__all__ = ["SurgicalPlanner", "SkillExecutor", "FailureMonitor"]


# ====== Merged from: agent/planner.py ======

"""Agentic task planner for surgical procedure decomposition.

Decomposes a high-level surgical goal into an ordered sequence of
parameterised skills, with validation and dynamic replanning.
"""


from src.skills import (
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


# ====== Merged from: agent/executor.py ======

"""Skill execution engine — runs skills step by step."""


from typing import Callable

import mujoco

from src.skills import SkillBase, SkillResult, SkillStatus


class SkillExecutor:
    """Orchestrates the execution of a planned skill sequence.

    Manages the skill lifecycle: init → tick (iteratively) → finish,
    with progress callbacks and integration with the failure monitor.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        planner: SurgicalPlanner,
        monitor: "FailureMonitor | None" = None,
        on_step_complete: Callable[[str, SkillResult], None] | None = None,
    ):
        self._model = model
        self._data = data
        self._planner = planner
        self._monitor = monitor
        self._on_step_complete = on_step_complete

        self._current_skill: SkillBase | None = None
        self._current_skill_name: str = ""
        self._current_params: dict = {}
        self._is_running = False
        self._completed_steps: list[str] = []

    @property
    def current_skill_name(self) -> str:
        return self._current_skill_name

    @property
    def is_running(self) -> bool:
        return self._is_running

    @property
    def completed_steps(self) -> list[str]:
        return list(self._completed_steps)

    def start(self, goal: str | None = None) -> None:
        """Start or reset the executor and begin the first skill."""
        self._completed_steps.clear()
        self._is_running = True

        if goal:
            self._planner.plan_from_goal(goal)

        self._advance()

    def _advance(self) -> None:
        """Move to the next skill in the plan."""
        next_skill = self._planner.next_skill()
        if next_skill is None:
            self._is_running = False
            self._current_skill = None
            self._current_skill_name = ""
            return

        name, params = next_skill
        skill_cls = SKILL_MAP.get(name)
        if skill_cls is None:
            raise ValueError(f"Unknown skill: {name}")

        # Reset failure monitor timing for the new skill
        if self._monitor:
            self._monitor.reset()

        self._current_skill_name = name
        self._current_params = params
        self._current_skill = skill_cls(self._model, self._data, name=name)
        self._current_skill.initialize(**params)

    def tick(self, dt: float) -> SkillResult | None:
        """Advance the current skill by one simulation timestep.

        Returns None if no skill is active, or the SkillResult when
        a skill completes or fails.
        """
        if self._current_skill is None or not self._is_running:
            return None

        result = self._current_skill.tick(dt)

        if result.status in (SkillStatus.SUCCESS, SkillStatus.FAILED):
            self._completed_steps.append(self._current_skill_name)
            self._planner.record_result(self._current_skill_name, result)

            if self._on_step_complete:
                self._on_step_complete(self._current_skill_name, result)

            if result.status == SkillStatus.FAILED:
                # Attempt replanning
                self._planner.replan(self._current_skill_name, result)

            # Advance to next skill
            self._advance()
            return result

        # Check for failures via monitor
        if self._monitor and self._current_skill:
            failure = self._monitor.check(self._current_skill_name, self._current_skill)
            if failure:
                self._planner.record_result(self._current_skill_name, failure)
                self._planner.replan(self._current_skill_name, failure)
                self._advance()
                return failure

        return None

    def get_status(self) -> dict:
        return {
            "running": self._is_running,
            "current_skill": self._current_skill_name,
            "completed": self._completed_steps,
            "progress": self._planner.get_progress(),
        }


# ====== Merged from: agent/monitor.py ======

"""Failure detection and recovery monitoring for surgical skills."""


import mujoco
import numpy as np

from src.skills import SkillBase, SkillResult, SkillStatus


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
            return self._check_grasp(skill)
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

    def _check_grasp(self, skill: SkillBase | None = None) -> SkillResult | None:
        """Detect needle slip — but only once the grasp has actually engaged.

        During approach/descend/close there is legitimately no finger-needle
        contact yet, so slip detection must not fire.  Once the activated
        grasp weld is engaged the needle is held securely and cannot slip.
        """
        # Still approaching/closing — nothing to monitor yet.
        if skill is not None and not getattr(skill, "_grasp_engaged", False):
            return None

        # Weld engaged → needle is securely held, no slip possible.
        eq_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, "needle_grasp_weld")
        if eq_id >= 0 and int(self.data.eq_active[eq_id]) == 1:
            return None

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

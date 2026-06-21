"""ARSA-X — Agentic Robotic Surgery Assistant eXtended.

Consolidated module structure:
  src/env.py       — Robot model, scene, tissue, sensors
  src/skills.py    — Skill base + all 9 surgical skills + registry
  src/control.py   — IK, teleop, autonomous, latency, residual controller
  src/agent.py     — Planner, executor, failure monitor
  src/analysis.py  — Stress evaluation, policy card generator
"""

__version__ = "1.0.0"
__author__ = "ARSA-X Team"


# Re-export all public symbols from consolidated modules for convenience
from . import env
from . import skills
from . import control
from . import agent
from . import analysis

# Environment layer
from .env import (
    SurgicalScene, DeformableTissue, ARSALRobot,
    build_scene_model, build_scene_model_from_xml,
    build_combined_model,
    PANDA_JOINTS, ALLEGRO_JOINTS,
    ALLEGRO_OPEN, ALLEGRO_CLOSE, ALLEGRO_PINCH,
    HAND_PREFIX, HAND_KP, HAND_KV,
    MANAGERIE_MISSING, PANDA_DIR, ALLEGRO_DIR,
    NEEDLE_WELD_NAME,
    activate_needle_weld, release_needle_weld,
    get_joint_qposadr,
    SensorSuite,
)

# Skills layer
from .skills import (
    SkillBase, SkillResult, SkillStatus,
    GraspNeedle, OrientNeedle, InsertNeedle,
    PullSuture, TieKnot, RegraspNeedle,
    StabilizeTissue, ReleaseObject, FingerGait,
    SKILL_REGISTRY, get_skill,
)

# Control layer
from .control import (
    ArmIK, TeleopController, AutonomousController,
    LatencySimulator, ResidualSurgicalController,
    ResidualState,
)

# Agent layer
from .agent import (
    SurgicalPlanner, SkillExecutor, FailureMonitor,
    SUTURE_WORKFLOW, DOUBLE_SUTURE_WORKFLOW,
    MATTRESS_SUTURE_WORKFLOW, FIGURE_EIGHT_WORKFLOW,
    RUNNING_SUTURE_WORKFLOW, SKILL_MAP,
)

# Analysis layer
from .analysis import (
    SurgicalStressEvaluator, generate_policy_card,
)

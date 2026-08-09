"""SortSense - a tactile mass-sorting cell built on MuJoCo.

Public API:
    SortSenseCell      the simulated cell (model, sensors, motion primitives)
    DifferentialIK     damped least-squares Cartesian IK on a MuJoCo site
    SortingTask        pick / weigh / classify / place state machine
    EpisodeLogger      JSONL + summary dataset writer
    VideoRecorder      offscreen MuJoCo renderer with an optional HUD
"""

from .cell import SortSenseCell, smoothstep
from .kinematics import DifferentialIK, IKSolution, tool_down_quat
from .task import SortingTask, TaskConfig, TaskResult
from .dataset import EpisodeLogger
from .recording import VideoRecorder

__all__ = [
    "SortSenseCell",
    "smoothstep",
    "DifferentialIK",
    "IKSolution",
    "tool_down_quat",
    "SortingTask",
    "TaskConfig",
    "TaskResult",
    "EpisodeLogger",
    "VideoRecorder",
]

__version__ = "1.0.0"

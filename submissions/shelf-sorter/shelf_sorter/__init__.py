"""ShelfSorter - a long-horizon MuJoCo parcel-sorting cell.

The package is intentionally small and dependency-light so that a reviewer can
read it end to end:

* shelf_sorter.env      - thin, well documented wrapper around the MJCF model
* shelf_sorter.ik       - damped least-squares differential inverse kinematics
* shelf_sorter.planner  - finite-state machine that sequences the long-horizon task
* shelf_sorter.recorder - demo-video writer and trajectory dataset writer
"""

from .env import EnvConfig, ShelfSorterEnv
from .ik import DifferentialIK, IKConfig
from .planner import PlannerConfig, SortingPlanner, Waypoint
from .recorder import EpisodeRecorder, RecorderConfig

__all__ = [
    "EnvConfig",
    "ShelfSorterEnv",
    "DifferentialIK",
    "IKConfig",
    "PlannerConfig",
    "SortingPlanner",
    "Waypoint",
    "EpisodeRecorder",
    "RecorderConfig",
]

__version__ = "1.0.0"

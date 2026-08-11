"""BinBot Sorter - a self-contained MuJoCo colour-sorting manipulation cell.

The package is deliberately small and dependency-light:

* :mod:`binbot.kinematics` - damped-least-squares differential IK.
* :mod:`binbot.controller` - joint-space and gripper servo loops.
* :mod:`binbot.env`        - the simulation wrapper (reset / step / observe).
* :mod:`binbot.policy`     - the finite-state autonomous sorting policy.
* :mod:`binbot.recorder`   - video rendering and trajectory dataset writing.
"""

from .controller import ArmController, GripperController
from .env import BinBotEnv, EnvConfig
from .kinematics import DiffIK, IKResult
from .policy import PolicyState, SortingPolicy
from .recorder import TrajectoryWriter, VideoRecorder

__version__ = "1.0.0"

__all__ = [
    "ArmController",
    "BinBotEnv",
    "DiffIK",
    "EnvConfig",
    "GripperController",
    "IKResult",
    "PolicyState",
    "SortingPolicy",
    "TrajectoryWriter",
    "VideoRecorder",
    "__version__",
]


"""A finite-state autonomous policy that sorts cubes by colour.

The policy is intentionally transparent rather than learned: every transition
is guarded by a measurable condition (Cartesian error, tactile contact, finger
stall, timeout), which makes the behaviour easy to inspect frame by frame in
the demo video and easy to reuse as a scripted expert for data collection.

State machine
-------------

    SELECT -> PREGRASP -> DESCEND -> CLOSE -> LIFT
                 ^                              |
                 |                              v
              (retry)                       TRANSFER
                 |                              |
                 +----------- RELEASE <-- DESCEND_BIN
                                  |
                                  v
                               RETRACT -> SELECT / DONE
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from .env import HOME_QPOS, BinBotEnv
from .kinematics import DiffIK


class PolicyState(enum.Enum):
    SELECT = "select"
    PREGRASP = "pregrasp"
    DESCEND = "descend"
    CLOSE = "close"
    LIFT = "lift"
    TRANSFER = "transfer"
    DESCEND_BIN = "descend_bin"
    RELEASE = "release"
    RETRACT = "retract"
    DONE = "done"


@dataclass
class PolicyStats:
    grasp_attempts: int = 0
    grasp_successes: int = 0
    placements: int = 0
    retries: int = 0
    state_log: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "grasp_attempts": self.grasp_attempts,
            "grasp_successes": self.grasp_successes,
            "placements": self.placements,
            "retries": self.retries,
        }


# Vertical offset between the grasp site (which sits at the fingertips) and the
# centre of the friction pads. Descending to cube_z + this value puts the pads
# squarely on the middle of a cube face.
PAD_CENTRE_OFFSET = 0.030


class SortingPolicy:
    """Pick every cube on the bench and drop it into the matching bin."""

    def __init__(
        self,
        env: BinBotEnv,
        hover_height: float = 0.15,
        transfer_height: float = 0.26,
        release_height: float = 0.10,
        pos_tol: float = 0.008,
        max_retries: int = 2,
    ) -> None:
        self.env = env
        self.hover_height = float(hover_height)
        self.transfer_height = float(transfer_height)
        self.release_height = float(release_height)
        self.pos_tol = float(pos_tol)
        self.max_retries = int(max_retries)

        self.state = PolicyState.SELECT
        self.stats = PolicyStats()
        self.target_cube: Optional[str] = None
        self._retries = 0
        self._state_time = 0.0
        self._goal_pos = np.zeros(3)
        self._goal_quat = DiffIK.top_down_quat(0.0)

        # generous per-state budgets; exceeding one aborts the sub-task safely
        self._timeouts = {
            PolicyState.PREGRASP: 6.0,
            PolicyState.DESCEND: 4.0,
            PolicyState.CLOSE: 2.0,
            PolicyState.LIFT: 4.0,
            PolicyState.TRANSFER: 7.0,
            PolicyState.DESCEND_BIN: 4.0,
            PolicyState.RELEASE: 1.2,
            PolicyState.RETRACT: 5.0,
        }

    # --------------------------------------------------------------- utilities
    def reset(self) -> None:
        self.state = PolicyState.SELECT
        self.stats = PolicyStats()
        self.target_cube = None
        self._retries = 0
        self._state_time = 0.0

    def _switch(self, state: PolicyState) -> None:
        self.state = state
        self._state_time = 0.0
        self.stats.state_log.append(state.value)

    def _timed_out(self) -> bool:
        budget = self._timeouts.get(self.state)
        return budget is not None and self._state_time > budget

    @staticmethod
    def _canonical_yaw(yaw: float) -> float:
        """Map a cube yaw onto the smallest equivalent wrist rotation.

        A cube has 90-degree symmetry, so aligning the fingers never needs more
        than +/- 45 degrees of wrist travel.
        """
        quarter = np.pi / 2.0
        return float(((yaw + quarter / 2.0) % quarter) - quarter / 2.0)

    def _reached(self, tol: float | None = None) -> bool:
        tol = self.pos_tol if tol is None else tol
        ee_pos, _ = self.env.ee_pose()
        return bool(np.linalg.norm(ee_pos - self._goal_pos) < tol)

    def _drive(self) -> None:
        self.env.command_pose(self._goal_pos, self._goal_quat)

    def _set_goal(self, pos, yaw: float | None = None) -> None:
        self._goal_pos = np.asarray(pos, dtype=float)
        if yaw is not None:
            self._goal_quat = DiffIK.top_down_quat(yaw)

    # ------------------------------------------------------------------- logic
    def act(self) -> PolicyState:
        """Run one control tick of the state machine."""
        env = self.env
        self._state_time += env.control_dt

        if self.state is PolicyState.SELECT:
            pending = env.pending_cubes()
            if not pending:
                self._switch(PolicyState.DONE)
                return self.state
            ee_pos, _ = env.ee_pose()
            self.target_cube = min(
                pending,
                key=lambda name: float(
                    np.linalg.norm(env.cube_pose(name)[0][:2] - ee_pos[:2])
                ),
            )
            self._retries = 0
            env.gripper.open()
            self._switch(PolicyState.PREGRASP)
            return self.state

        if self.state is PolicyState.DONE:
            env.command_joints(HOME_QPOS)
            return self.state

        assert self.target_cube is not None
        cube_pos, _ = env.cube_pose(self.target_cube)
        yaw = self._canonical_yaw(env.cube_yaw(self.target_cube))
        colour = env.cube_colour[self.target_cube]

        if self.state is PolicyState.PREGRASP:
            self._set_goal(cube_pos + np.array([0.0, 0.0, self.hover_height]), yaw)
            self._drive()
            env.gripper.open()
            if self._reached(0.012) or self._timed_out():
                self._switch(PolicyState.DESCEND)

        elif self.state is PolicyState.DESCEND:
            self._set_goal(cube_pos + np.array([0.0, 0.0, PAD_CENTRE_OFFSET]), yaw)
            self._drive()
            if self._reached(0.006) or self._timed_out():
                self.stats.grasp_attempts += 1
                env.gripper.close()
                self._switch(PolicyState.CLOSE)

        elif self.state is PolicyState.CLOSE:
            self._drive()
            env.gripper.close()
            if env.gripper.is_grasping():
                self.stats.grasp_successes += 1
                self._switch(PolicyState.LIFT)
            elif self._timed_out():
                # nothing between the pads - back off and try once more
                self._retries += 1
                self.stats.retries += 1
                env.gripper.open()
                if self._retries > self.max_retries:
                    self._switch(PolicyState.RETRACT)
                else:
                    self._switch(PolicyState.PREGRASP)

        elif self.state is PolicyState.LIFT:
            self._set_goal(
                np.array([cube_pos[0], cube_pos[1], env.bin_position(colour)[2] + self.transfer_height]),
                yaw,
            )
            self._drive()
            if self._reached(0.02) or self._timed_out():
                self._switch(PolicyState.TRANSFER)

        elif self.state is PolicyState.TRANSFER:
            bin_pos = env.bin_position(colour)
            self._set_goal(
                np.array([bin_pos[0], bin_pos[1], bin_pos[2] + self.transfer_height]),
                yaw,
            )
            self._drive()
            if self._reached(0.02) or self._timed_out():
                self._switch(PolicyState.DESCEND_BIN)

        elif self.state is PolicyState.DESCEND_BIN:
            bin_pos = env.bin_position(colour)
            self._set_goal(
                np.array([bin_pos[0], bin_pos[1], bin_pos[2] + self.release_height]),
                yaw,
            )
            self._drive()
            if self._reached(0.015) or self._timed_out():
                env.gripper.open()
                self._switch(PolicyState.RELEASE)

        elif self.state is PolicyState.RELEASE:
            self._drive()
            env.gripper.open()
            if env.gripper.width > 0.030 or self._timed_out():
                self.stats.placements += 1
                self._switch(PolicyState.RETRACT)

        elif self.state is PolicyState.RETRACT:
            env.command_joints(HOME_QPOS)
            if env.arm.is_settled(HOME_QPOS, pos_tol=0.06) or self._timed_out():
                self.target_cube = None
                self._switch(PolicyState.SELECT)

        return self.state

    # ------------------------------------------------------------------ report
    def info(self) -> Dict[str, Any]:
        return {
            "state": self.state.value,
            "target_cube": self.target_cube,
            "grasping": self.env.gripper.is_grasping(),
            **self.stats.as_dict(),
        }


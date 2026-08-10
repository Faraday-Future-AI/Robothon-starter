"""Finite-state machine that turns the sorting goal into a motion sequence.

Each parcel is handled by an eight stage sub-sequence:

    approach -> descend -> close -> lift -> transfer -> place -> release -> retreat

The approach and descend stages track the live parcel pose, so the plan stays
closed-loop with respect to the randomised layout. Every stage has a hold time
and a timeout, which makes the whole episode deterministic in wall-clock terms
and keeps the demo video reproducible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from .env import (
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    PARCEL_COLOURS,
    PARCEL_HALF_SIZE,
    TABLE_HEIGHT,
    ShelfSorterEnv,
    downward_quat,
)
from .ik import DifferentialIK


@dataclass
class Waypoint:
    """A single Cartesian stage of the plan."""

    label: str
    position: np.ndarray
    yaw: float
    gripper: float
    hold_time: float = 0.0
    position_tolerance: float = 0.012
    timeout: float = 8.0
    track_colour: Optional[str] = None


@dataclass
class PlannerConfig:
    hover_height: float = 0.14
    grasp_z_offset: float = 0.0
    transfer_height: float = 0.24
    release_height: float = 0.135
    grasp_settle: float = 0.7
    release_settle: float = 0.4
    stage_timeout: float = 8.0
    approach_tolerance: float = 0.015
    grasp_tolerance: float = 0.006


class SortingPlanner:
    """Drives the arm through the full long-horizon sorting episode."""

    def __init__(
        self,
        env: ShelfSorterEnv,
        ik: DifferentialIK,
        config: PlannerConfig | None = None,
        order: Sequence[str] | None = None,
    ) -> None:
        self.env = env
        self.ik = ik
        self.config = config or PlannerConfig()
        self.order: Tuple[str, ...] = tuple(order or PARCEL_COLOURS)

        self._pending: List[str] = list(self.order)
        self._queue: List[Waypoint] = []
        self._current: Optional[Waypoint] = None
        self._stage_start = 0.0
        self._hold_start: Optional[float] = None
        self._seed = env.arm_qpos.copy()

        self.active_colour: Optional[str] = None
        self.finished = False
        self.events: List[dict] = []

    # ------------------------------------------------------------- planning

    def _parcel_yaw(self, colour: str) -> float:
        """Yaw of the parcel folded into the 90 degree symmetry of a cube."""
        body_id = mujoco.mj_name2id(self.env.model, mujoco.mjtObj.mjOBJ_BODY, "parcel_" + colour)
        quat = self.env.data.xquat[body_id]
        yaw = math.atan2(
            2.0 * (quat[0] * quat[3] + quat[1] * quat[2]),
            1.0 - 2.0 * (quat[2] * quat[2] + quat[3] * quat[3]),
        )
        quarter = 0.5 * math.pi
        return (yaw + 0.25 * math.pi) % quarter - 0.25 * math.pi

    def _plan_for(self, colour: str) -> List[Waypoint]:
        cfg = self.config
        parcel = self.env.parcel_pos(colour)
        bin_target = self.env.bin_pos(colour)
        yaw = self._parcel_yaw(colour)

        grasp_z = TABLE_HEIGHT + PARCEL_HALF_SIZE + cfg.grasp_z_offset
        above = np.array([parcel[0], parcel[1], grasp_z + cfg.hover_height])
        at_parcel = np.array([parcel[0], parcel[1], grasp_z])
        transfer = np.array([bin_target[0], bin_target[1], TABLE_HEIGHT + cfg.transfer_height])
        release = np.array([bin_target[0], bin_target[1], TABLE_HEIGHT + cfg.release_height])

        return [
            Waypoint("approach:" + colour, above, yaw, GRIPPER_OPEN,
                     position_tolerance=cfg.approach_tolerance, timeout=cfg.stage_timeout,
                     track_colour=colour),
            Waypoint("descend:" + colour, at_parcel, yaw, GRIPPER_OPEN,
                     position_tolerance=cfg.grasp_tolerance, timeout=cfg.stage_timeout,
                     track_colour=colour),
            Waypoint("close:" + colour, at_parcel, yaw, GRIPPER_CLOSED,
                     hold_time=cfg.grasp_settle, position_tolerance=0.02,
                     timeout=cfg.stage_timeout),
            Waypoint("lift:" + colour, above, yaw, GRIPPER_CLOSED,
                     position_tolerance=cfg.approach_tolerance, timeout=cfg.stage_timeout),
            Waypoint("transfer:" + colour, transfer, 0.0, GRIPPER_CLOSED,
                     position_tolerance=cfg.approach_tolerance, timeout=cfg.stage_timeout),
            Waypoint("place:" + colour, release, 0.0, GRIPPER_CLOSED,
                     position_tolerance=cfg.grasp_tolerance, timeout=cfg.stage_timeout),
            Waypoint("release:" + colour, release, 0.0, GRIPPER_OPEN,
                     hold_time=cfg.release_settle, position_tolerance=0.02,
                     timeout=cfg.stage_timeout),
            Waypoint("retreat:" + colour, transfer, 0.0, GRIPPER_OPEN,
                     position_tolerance=cfg.approach_tolerance, timeout=cfg.stage_timeout),
        ]

    # -------------------------------------------------------------- stepping

    def _activate_next(self) -> bool:
        if not self._queue:
            if not self._pending:
                self.finished = True
                self.active_colour = None
                return False
            self.active_colour = self._pending.pop(0)
            self._queue = self._plan_for(self.active_colour)

        self._current = self._queue.pop(0)
        self._stage_start = self.env.time
        self._hold_start = None
        self.events.append(
            {"time": self.env.time, "stage": self._current.label, "event": "enter"}
        )
        return True

    def step(self) -> str:
        """Emit one control command; returns the label of the active stage."""
        if self.finished:
            return "done"

        if self._current is None and not self._activate_next():
            return "done"

        waypoint = self._current
        assert waypoint is not None

        target = np.array(waypoint.position, dtype=float)
        if waypoint.track_colour is not None:
            live = self.env.parcel_pos(waypoint.track_colour)
            target[0] = live[0]
            target[1] = live[1]

        solution, _ = self.ik.solve(
            self.env.data, target, downward_quat(waypoint.yaw), seed=self._seed
        )
        self._seed = solution
        self.env.set_arm_target(solution)
        self.env.set_gripper(waypoint.gripper)

        error = float(np.linalg.norm(self.env.ee_pos - target))
        if error < waypoint.position_tolerance and self._hold_start is None:
            self._hold_start = self.env.time

        elapsed = self.env.time - self._stage_start
        settled = (
            self._hold_start is not None
            and self.env.time - self._hold_start >= waypoint.hold_time
        )
        timed_out = elapsed > waypoint.timeout

        if settled or timed_out:
            self.events.append(
                {
                    "time": self.env.time,
                    "stage": waypoint.label,
                    "event": "timeout" if timed_out and not settled else "complete",
                    "position_error": error,
                }
            )
            self._current = None

        return waypoint.label

    # ---------------------------------------------------------------- report

    def summary(self) -> dict:
        progress = self.env.task_progress()
        return {
            "finished": self.finished,
            "parcels_sorted": int(sum(1 for done in progress.values() if done)),
            "parcels_total": len(progress),
            "per_parcel": progress,
            "stage_events": self.events,
        }

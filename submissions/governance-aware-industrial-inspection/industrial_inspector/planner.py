"""Deterministic mission routes and local waypoint controller."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


CHECKPOINTS = {
    "P-03": np.array([-2.45, 1.10]),
    "E-07": np.array([2.1, 1.8]),
    "V-02": np.array([3.50, -2.0]),
    "MISSION_COMPLETE": np.array([-3.40, -2.85]),
}


@dataclass
class WaypointController:
    # Asset inspection waypoints intentionally stop outside the rover bumper
    # and rangefinder safety envelope.
    tolerance: float = 0.50
    max_speed: float = 0.65

    @staticmethod
    def wrap(angle: float) -> float:
        return float(np.arctan2(np.sin(angle), np.cos(angle)))

    def command(
        self, position: np.ndarray, yaw: float, target: np.ndarray, ranges: np.ndarray
    ) -> tuple[float, float, bool]:
        delta = target - position[:2]
        distance = float(np.linalg.norm(delta))
        if distance <= self.tolerance:
            return 0.0, 0.0, True
        desired = float(np.arctan2(delta[1], delta[0]))
        error = self.wrap(desired - yaw)
        angular = float(np.clip(2.2 * error, -1.25, 1.25))
        alignment = max(0.0, 1.0 - abs(error) / 1.2)
        linear = min(self.max_speed, 0.65 * distance) * alignment
        if ranges[0] < 0.08:
            linear = 0.0
            angular = 1.0 if ranges[1] >= ranges[2] else -1.0
        elif min(ranges[1], ranges[2]) < 0.20:
            # Side rays are recorded for clearance awareness. The forward ray
            # remains authoritative for braking so close parallel walls do not
            # deadlock differential-drive motion.
            linear *= 0.8
        return linear, float(np.clip(angular, -1.4, 1.4)), False


def route_for_leg(scenario: str, checkpoint: str, replanned: bool = False) -> list[np.ndarray]:
    if checkpoint == "P-03":
        return [np.array([-3.0, -0.2]), np.array([-2.65, 0.85]), CHECKPOINTS[checkpoint]]
    if checkpoint == "E-07":
        if scenario == "governance_breach" and not replanned:
            return [np.array([0.65, 0.1]), CHECKPOINTS[checkpoint]]
        return [
            np.array([-3.15, 0.35]),
            np.array([-2.95, 2.20]),
            np.array([1.95, 2.20]),
            CHECKPOINTS[checkpoint],
        ]
    if checkpoint == "V-02":
        return [
            np.array([1.10, 2.75]),
            np.array([3.70, 2.85]),
            np.array([3.75, -1.35]),
            CHECKPOINTS[checkpoint],
        ]
    if checkpoint == "MISSION_COMPLETE":
        return [
            np.array([3.70, -2.80]),
            np.array([0.50, -3.15]),
            np.array([-2.90, -3.15]),
            CHECKPOINTS[checkpoint],
        ]
    raise ValueError(f"Unknown checkpoint: {checkpoint}")

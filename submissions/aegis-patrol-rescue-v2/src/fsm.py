"""6-state closed-loop finite state machine — Campus Hazard Responder.

Each state maps to a stage in the real-world workflow a campus security
robot would follow when encountering a suspicious object:

    PATROL  →  SCAN  →  DETECT  →  ASSESS  →  RESPOND  →  REPORT

All transitions are sensor-gated. Time is never used to trigger a
transition — only the sensor reading (distance, bearing, contact) decides.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path


class State(str, Enum):
    """The six task states. Short string values are used by the HUD overlay."""

    PATROL = "PATROL"
    SCAN = "SCAN"
    DETECT = "DETECT"
    ASSESS = "ASSESS"
    RESPOND = "RESPOND"
    REPORT = "REPORT"


# Color scheme for HUD overlay AND for the laser beam (see laser.py).
# Reused in src/hud.py and src/laser.py.
STATE_COLORS: dict[str, tuple[float, float, float, float]] = {
    "PATROL":  (0.0, 1.0, 0.0, 0.30),  # green
    "SCAN":    (0.0, 1.0, 1.0, 0.40),  # cyan
    "DETECT":  (1.0, 1.0, 0.0, 0.55),  # yellow
    "ASSESS":  (1.0, 0.5, 0.0, 0.65),  # orange
    "RESPOND": (1.0, 0.0, 0.0, 0.80),  # red
    "REPORT":  (0.7, 0.0, 1.0, 0.55),  # purple
}


@dataclass
class SensorReading:
    """Snapshot of all sensor inputs at one step. Pure data, no behavior."""

    ball_distance: float = float("inf")
    ball_bearing: float = 0.0  # signed angle to ball, radians, body frame
    ball_in_sight: bool = False
    ball_close: bool = False
    in_collision: bool = False
    t: float = 0.0


@dataclass
class FSM:
    """A 6-state finite state machine with full transition logging.

    The state machine is the single source of truth for the robot's
    "intent" — the controller reads the current state and emits body-frame
    velocity commands. The transition log is exported for ablation and
    audit; the report time is recorded when the final state is reached.
    """

    state: State = State.PATROL
    transitions: list[tuple[State, State, float, str]] = field(default_factory=list)
    report_time: float | None = None

    # --- thresholds (all in SI units / radians) -----------------------------
    scan_distance: float = 1.5          # ball must be within 1.5 m → SCAN
    detect_distance: float = 0.8        # ball must be within 0.8 m → DETECT
    assess_distance: float = 0.45       # ball must be within 0.45 m → ASSESS
    respond_distance: float = 0.30      # ball must be within 0.30 m → RESPOND
    report_distance: float = 0.18       # ball must be within 0.18 m → REPORT
    bearing_align_tol: float = 0.6      # ~34° acceptable yaw error for transitions

    def step(self, sensor: SensorReading) -> State:
        """Advance the FSM by exactly one step using only sensor data.

        Each branch is a sensor threshold comparison — never a time check.
        """
        prev = self.state
        reason = ""

        if self.state == State.PATROL:
            if sensor.ball_distance < self.scan_distance:
                self.state = State.SCAN
                reason = "ball_within_scan_radius"
        elif self.state == State.SCAN:
            if sensor.ball_distance < self.detect_distance:
                self.state = State.DETECT
                reason = "ball_within_detect_radius"
        elif self.state == State.DETECT:
            if sensor.ball_distance < self.assess_distance and abs(sensor.ball_bearing) < self.bearing_align_tol:
                self.state = State.ASSESS
                reason = "ball_close_and_aligned"
        elif self.state == State.ASSESS:
            if sensor.ball_distance < self.respond_distance:
                self.state = State.RESPOND
                reason = "ball_at_response_boundary"
        elif self.state == State.RESPOND:
            if sensor.ball_distance < self.report_distance:
                self.state = State.REPORT
                self.report_time = sensor.t
                reason = "ball_within_report_radius"
        # REPORT is terminal

        if prev != self.state:
            self.transitions.append((prev, self.state, sensor.t, reason))
        return self.state

    @property
    def is_terminal(self) -> bool:
        return self.state == State.REPORT

    def export_log(self, path: Path) -> None:
        """Write transition log to disk for ablation and audit."""
        rows = [
            {
                "from": str(frm),
                "to": str(to),
                "t": round(t, 4),
                "reason": reason,
            }
            for frm, to, t, reason in self.transitions
        ]
        path.write_text(
            json.dumps(
                {"transitions": rows, "report_time": self.report_time, "final_state": str(self.state)},
                indent=2,
            )
        )

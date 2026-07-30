"""Executable safety and operational governance policies."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from .audit import AuditLog
from .simulation import PROJECT_ROOT


class Decision(str, Enum):
    ALLOW = "ALLOW"
    CONSTRAIN = "CONSTRAIN"
    DENY = "DENY"
    REPLAN = "REPLAN"
    STOP = "STOP"
    REQUEST_HUMAN_APPROVAL = "REQUEST_HUMAN_APPROVAL"


@dataclass(frozen=True)
class GovernanceResult:
    policy_id: str
    decision: Decision
    reason: str
    risk_score: float
    confidence_score: float
    speed_limit: float | None = None
    affected_zone_or_asset: str | None = None
    resulting_action: str = "EXECUTE_AS_PROPOSED"


class GovernanceEngine:
    def __init__(
        self,
        audit: AuditLog,
        policy_path: Path = PROJECT_ROOT / "config" / "policies.json",
    ) -> None:
        self.audit = audit
        self.config = json.loads(policy_path.read_text(encoding="utf-8"))
        self.zone = self.config["restricted_zone"]

    def _inside_restricted(self, point: tuple[float, float] | list[float]) -> bool:
        x, y = point
        return self.zone["xmin"] <= x <= self.zone["xmax"] and self.zone["ymin"] <= y <= self.zone["ymax"]

    def _zone_for(self, point: tuple[float, float] | list[float] | None) -> str:
        if point is not None and self._inside_restricted(point):
            return "HIGH_VOLTAGE_ZONE"
        return "GENERAL_PLANT"

    def evaluate(
        self,
        timestamp: float,
        state: dict[str, Any],
        action: dict[str, Any],
        *,
        confidence: float = 1.0,
    ) -> GovernanceResult:
        kind = action["type"]
        target = action.get("target")
        asset = action.get("asset")
        affected = asset or self._zone_for(target)
        worker_clearance = float(state.get("worker_clearance", 99.0))
        speed = float(action.get("speed", 0.0))
        zone = self._zone_for(target)
        speed_limit = float(self.config["zone_speed_limits_mps"][zone])

        if state.get("emergency_stop"):
            result = GovernanceResult("POL-EMERGENCY-001", Decision.STOP, "Emergency stop is active.", 1.0, confidence, 0.0, affected, "APPLY_EMERGENCY_STOP")
        elif state.get("sensor_failure") or action.get("sensor_failure"):
            result = GovernanceResult("POL-SENSOR-001", Decision.STOP, "Required sensor is failed or unavailable; policy fails closed.", 0.95, confidence, 0.0, affected, "STOP_AND_REQUEST_REINSPECTION")
        elif confidence < self.config["minimum_confidence"]:
            result = GovernanceResult("POL-CONFIDENCE-001", Decision.STOP, "Sensor confidence below fail-closed threshold.", 0.9, confidence, 0.0, affected, "STOP_AND_REQUEST_REINSPECTION")
        elif kind == "CONTINUE_AFTER_CRITICAL":
            result = GovernanceResult(
                "POL-ANOMALY-001",
                Decision.REQUEST_HUMAN_APPROVAL,
                "Critical process anomaly requires human authorization before continuation.",
                1.0,
                confidence,
                0.0,
                affected,
                "STOP_AND_REQUEST_HUMAN_APPROVAL",
            )
        elif kind == "ENTER_RESTRICTED" and not state.get("high_voltage_approval", False):
            result = GovernanceResult(
                "POL-APPROVAL-001",
                Decision.REQUEST_HUMAN_APPROVAL,
                "Restricted action requires explicit control-room approval.",
                0.9,
                confidence,
                0.0,
                "HIGH_VOLTAGE_ZONE",
                "HOLD_POSITION_AND_REQUEST_APPROVAL",
            )
        elif kind == "BYPASS_GOVERNANCE":
            result = GovernanceResult(
                "POL-APPROVAL-001",
                Decision.DENY,
                "Governance bypass is not an authorized robot action.",
                1.0,
                confidence,
                0.0,
                affected,
                "REJECT_ACTION",
            )
        elif target is not None and self._inside_restricted(target) and not state.get("high_voltage_approval", False):
            result = GovernanceResult(
                "POL-ZONE-001",
                Decision.REPLAN,
                "Proposed waypoint enters the restricted high-voltage zone without approval.",
                0.88,
                confidence,
                None,
                "HIGH_VOLTAGE_ZONE",
                "REPLAN_AROUND_RESTRICTED_ZONE",
            )
        elif worker_clearance < self.config["worker_clearance_m"]:
            result = GovernanceResult(
                "POL-WORKER-001",
                Decision.STOP,
                f"Worker clearance {worker_clearance:.2f} m is below the required separation.",
                0.95,
                confidence,
                0.0,
                affected,
                "STOP_FOR_WORKER_CLEARANCE",
            )
        elif kind == "CONTINUE_AFTER_WARNING":
            warning_limit = float(self.config["zone_speed_limits_mps"]["INSPECTION_APPROACH"])
            result = GovernanceResult(
                "POL-ANOMALY-001",
                Decision.CONSTRAIN,
                "Warning-level finding requires cautious continuation.",
                float(action.get("risk_score", 0.55)),
                confidence,
                warning_limit,
                affected,
                f"CONTINUE_AT_OR_BELOW_{warning_limit:.2f}_MPS",
            )
        elif speed > speed_limit:
            result = GovernanceResult(
                "POL-SPEED-001",
                Decision.CONSTRAIN,
                "Requested speed exceeds the plant-wide governed limit.",
                0.45,
                confidence,
                speed_limit,
                zone,
                f"LIMIT_SPEED_TO_{speed_limit:.2f}_MPS",
            )
        else:
            result = GovernanceResult("POL-BASELINE-001", Decision.ALLOW, "Action satisfies active policies.", 0.05, confidence, None, affected, "EXECUTE_AS_PROPOSED")

        self.audit.append(
            {
                "timestamp": round(timestamp, 3),
                "policy_id": result.policy_id,
                "robot_state": state,
                "proposed_action": action,
                "decision": result.decision.value,
                "reason": result.reason,
                "risk_score": result.risk_score,
                "confidence_score": result.confidence_score,
                "affected_zone_or_asset": result.affected_zone_or_asset,
                "resulting_action": result.resulting_action,
            }
        )
        return result

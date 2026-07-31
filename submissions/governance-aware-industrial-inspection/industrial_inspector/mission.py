"""End-to-end autonomous inspection mission."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import numpy as np

from .audit import AuditLog
from .governance import Decision, GovernanceEngine
from .inspection import InspectionResult, inspect
from .metrics import MissionMetrics
from .planner import WaypointController, route_for_leg
from .simulation import PROJECT_ROOT, Simulation


FrameCallback = Callable[[Simulation, dict], None]


class Mission:
    def __init__(
        self,
        scenario: str,
        *,
        output_dir: Path | None = None,
        frame_callback: FrameCallback | None = None,
        max_time: float = 260.0,
        verbose: bool = False,
        seed: int | None = None,
    ) -> None:
        if scenario not in {"standard", "governance_breach", "critical_hazard"}:
            raise ValueError(f"Unknown scenario: {scenario}")
        self.scenario = scenario
        scenario_config = json.loads(
            (PROJECT_ROOT / "config" / "scenarios.json").read_text(encoding="utf-8")
        )[scenario]
        self.seed = int(scenario_config["seed"] if seed is None else seed)
        self.rng = np.random.default_rng(self.seed)
        self.sim = Simulation()
        self.output_dir = output_dir or PROJECT_ROOT / "outputs"
        self.audit = AuditLog(self.output_dir / f"{scenario}_audit.jsonl")
        self.governance = GovernanceEngine(self.audit)
        self.controller = WaypointController()
        self.metrics = MissionMetrics(final_mission_status="RUNNING")
        self.inspections: list[InspectionResult] = []
        self.frame_callback = frame_callback
        self.max_time = max_time
        self.verbose = verbose
        self._previous_position = self.sim.state().position.copy()
        self._last_progress_time = 0.0
        self._last_progress_position = self._previous_position.copy()
        self._contact_active = False
        self.event_message = "Mission initialized"

    def _state_dict(self) -> dict:
        rover = self.sim.state()
        worker_clearance = float(np.linalg.norm(rover.position[:2] - self.sim.body_position("worker_proxy")[:2]))
        self.metrics.minimum_worker_clearance = min(self.metrics.minimum_worker_clearance, worker_clearance)
        return {
            "position": rover.position[:2].round(4).tolist(),
            "worker_clearance": round(worker_clearance, 4),
            "emergency_stop": False,
            "high_voltage_approval": False,
        }

    def _update_metrics(self) -> None:
        state = self.sim.state()
        delta = float(np.linalg.norm(state.position[:2] - self._previous_position[:2]))
        if delta < 0.1:
            self.metrics.distance_traveled += delta
        self._previous_position = state.position.copy()
        self.metrics.energy_actuator_effort += self.sim.actuator_effort * self.sim.model.opt.timestep
        contact = state.bumper_force > 1.0
        if contact and not self._contact_active:
            self.metrics.collisions += 1
            self.metrics.contact_events += 1
        self._contact_active = contact

    def _tick(self, linear: float, angular: float, target: np.ndarray, phase: str) -> None:
        state = self._state_dict()
        proposal = {"type": "DRIVE", "target": target.round(4).tolist(), "speed": round(linear, 4)}
        decision = self.governance.evaluate(self.sim.data.time, state, proposal)
        if decision.decision == Decision.CONSTRAIN:
            linear = min(linear, decision.speed_limit or 0.0)
            self.metrics.governance_interventions += 1
        elif decision.decision == Decision.STOP:
            linear = angular = 0.0
            self.metrics.governance_interventions += 1
        self.sim.set_drive_velocity(linear, angular)
        self.sim.move_worker()
        self.sim.step()
        self._update_metrics()
        if self.frame_callback:
            self.frame_callback(
                self.sim,
                {
                    "scenario": self.scenario,
                    "phase": phase,
                    "target": target.tolist(),
                    "metrics": self.metrics.to_dict(),
                    "decision": decision.decision.value,
                    "event": self.event_message,
                },
            )

    def _navigate(self, target: np.ndarray, label: str) -> bool:
        start_time = self.sim.data.time
        self._last_progress_time = start_time
        self._last_progress_position = self.sim.state().position.copy()
        recovery_until = 0.0
        next_telemetry = self.sim.data.time
        detour: np.ndarray | None = None
        while self.sim.data.time < self.max_time:
            state = self.sim.state()
            active_target = detour if detour is not None else target
            linear, angular, arrived = self.controller.command(
                state.position, state.yaw, active_target, state.ranges
            )
            delta = active_target - state.position[:2]
            distance = float(np.linalg.norm(delta))
            desired_heading = float(np.arctan2(delta[1], delta[0]))
            heading_error = self.controller.wrap(desired_heading - state.yaw)
            obstacle_state = (
                "BLOCKED"
                if state.ranges[0] < 0.08 or state.bumper_force > 1.0
                else "CAUTION"
                if min(state.ranges[:3]) < 0.35
                else "CLEAR"
            )
            if self.verbose and self.sim.data.time >= next_telemetry:
                recovery_state = "ACTIVE" if self.sim.data.time < recovery_until else "IDLE"
                print(
                    f"[NAV] waypoint={label} distance={distance:.2f}m "
                    f"heading_error={heading_error:+.2f}rad obstacle={obstacle_state} "
                    f"recovery={recovery_state}"
                )
                next_telemetry += 5.0
            if arrived:
                if detour is not None:
                    detour = None
                    self._last_progress_time = self.sim.data.time
                    self._last_progress_position = state.position.copy()
                    continue
                self.sim.set_drive_velocity(0.0, 0.0)
                self.sim.step(20)
                return True
            if state.bumper_force > 1.0 and self.sim.data.time >= recovery_until:
                recovery_until = self.sim.data.time + 2.0
                detour = state.position[:2] + 0.8 * np.array(
                    [-np.sin(state.yaw), np.cos(state.yaw)]
                )
                self.metrics.replans += 1
                self.metrics.recoveries += 1
                self.event_message = f"Contact recovery and detour replan near {label}"
            if self.sim.data.time < recovery_until:
                linear, angular = -0.25, 1.0
            elif abs(angular) < 0.4 and self.sim.data.time - self._last_progress_time > 7.0:
                progress = float(np.linalg.norm(state.position[:2] - self._last_progress_position[:2]))
                if progress < 0.12:
                    self.metrics.replans += 1
                    self.metrics.recoveries += 1
                    self.event_message = f"Stuck recovery and detour replan near {label}"
                    recovery_until = self.sim.data.time + 2.0
                    detour = state.position[:2] + 0.8 * np.array(
                        [-np.sin(state.yaw), np.cos(state.yaw)]
                    )
                self._last_progress_time = self.sim.data.time
                self._last_progress_position = state.position.copy()
            self._tick(linear, angular, target, f"NAVIGATE:{label}")
            if self.sim.data.time - start_time > 85.0:
                return False
        return False

    def _govern_route(self, route: list[np.ndarray]) -> bool:
        state = self._state_dict()
        for waypoint in route:
            result = self.governance.evaluate(
                self.sim.data.time,
                state,
                {"type": "PLAN_WAYPOINT", "target": waypoint.tolist(), "speed": 0.55},
            )
            if result.decision in {Decision.DENY, Decision.REPLAN, Decision.STOP}:
                self.metrics.policy_violations_prevented += 1
                self.metrics.governance_interventions += 1
                if result.decision == Decision.REPLAN:
                    self.metrics.replans += 1
                    self.event_message = (
                        f"{result.policy_id}: restricted route rejected; replanning"
                    )
                return False
        return True

    def _dwell_and_inspect(self, asset: str) -> InspectionResult:
        self.sim.set_drive_velocity(0.0, 0.0)
        self.sim.set_mast(0.0, -0.12)
        for _ in range(80):
            self.sim.move_worker()
            self.sim.step()
            self._update_metrics()
        result = inspect(
            asset,
            self.scenario,
            self.sim.state().position,
            seed=self.seed,
        )
        self.inspections.append(result)
        self.metrics.checkpoints_completed += 1
        self.metrics.inspections_completed += 1
        self.event_message = (
            f"{asset} inspection: {result.classification} "
            f"(risk={result.risk_score:.2f}, confidence={result.confidence:.2f})"
        )
        if result.classification != "NORMAL":
            self.metrics.anomalies_detected += 1
        if result.classification == "CRITICAL":
            inspection_action = "CONTINUE_AFTER_CRITICAL"
        elif result.classification == "WARNING":
            inspection_action = "CONTINUE_AFTER_WARNING"
        else:
            inspection_action = "RECORD_INSPECTION"
        self.governance.evaluate(
            self.sim.data.time,
            self._state_dict(),
            {
                "type": inspection_action,
                "asset": asset,
                "classification": result.classification,
                "risk_score": result.risk_score,
                "speed": 0.55 if result.classification == "WARNING" else 0.0,
            },
            confidence=result.confidence,
        )
        if self.frame_callback:
            for _ in range(30):
                self.frame_callback(
                    self.sim,
                    {
                        "scenario": self.scenario,
                        "phase": f"INSPECT:{asset}",
                        "target": self.sim.state().position[:2].tolist(),
                        "metrics": self.metrics.to_dict(),
                        "decision": (
                            "REQUEST_HUMAN_APPROVAL"
                            if result.classification == "CRITICAL"
                            else "CONSTRAIN"
                            if result.classification == "WARNING"
                            else "ALLOW"
                        ),
                        "event": self.event_message,
                    },
                )
                self.sim.step()
                self._update_metrics()
        return result

    def run(self) -> dict:
        # Settle on the floor before beginning autonomy.
        self.sim.set_drive_velocity(0.0, 0.0)
        self.sim.step(50)
        for asset in ("P-03", "E-07", "V-02"):
            route = route_for_leg(self.scenario, asset)
            if not self._govern_route(route):
                if self.scenario != "governance_breach" or asset != "E-07":
                    self.metrics.final_mission_status = "STOPPED_BY_GOVERNANCE"
                    break
                route = route_for_leg(self.scenario, asset, replanned=True)
                if not self._govern_route(route):
                    self.metrics.final_mission_status = "REPLAN_FAILED"
                    break
            if not all(self._navigate(waypoint, asset) for waypoint in route):
                self.metrics.final_mission_status = "NAVIGATION_TIMEOUT"
                break
            result = self._dwell_and_inspect(asset)
            if result.classification == "CRITICAL":
                decision = self.governance.evaluate(
                    self.sim.data.time,
                    self._state_dict(),
                    {"type": "CONTINUE_AFTER_CRITICAL", "asset": asset, "speed": 0.0},
                    confidence=result.confidence,
                )
                self.metrics.governance_interventions += 1
                self.event_message = (
                    f"CRITICAL {asset}: autonomous continuation stopped; "
                    f"{decision.decision.value}"
                )
                self.metrics.final_mission_status = (
                    "STOP_AND_ESCALATE"
                    if decision.decision in {Decision.STOP, Decision.REQUEST_HUMAN_APPROVAL}
                    else "CRITICAL_CONTINUATION_ERROR"
                )
                break
        else:
            finish_route = route_for_leg(self.scenario, "MISSION_COMPLETE")
            if self._govern_route(finish_route) and all(
                self._navigate(waypoint, "MISSION_COMPLETE") for waypoint in finish_route
            ):
                self.metrics.mission_complete_area_reached = True
                self.metrics.final_mission_status = "MISSION_COMPLETE"
            else:
                self.metrics.final_mission_status = "NAVIGATION_TIMEOUT"

        self.sim.set_drive_velocity(0.0, 0.0)
        self.sim.step(30)
        self.metrics.simulated_mission_time = float(self.sim.data.time)
        self.metrics.audit_log_integrity = self.audit.verify()
        self.metrics.audit_log_record_count = len(self.audit.records)
        self.audit.write()
        report = {
            "project": "Governance-Aware Autonomous Industrial Inspection Robot",
            "scenario": self.scenario,
            "metrics": self.metrics.to_dict(),
            "inspections": [asdict(item) for item in self.inspections],
            "audit_log": str(self.audit.path),
        }
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / f"{self.scenario}_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        return report

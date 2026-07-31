"""Mission metrics and concise scorecard formatting."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class MissionMetrics:
    checkpoints_completed: int = 0
    inspections_completed: int = 0
    mission_complete_area_reached: bool = False
    collisions: int = 0
    contact_events: int = 0
    policy_violations_prevented: int = 0
    minimum_worker_clearance: float = 99.0
    distance_traveled: float = 0.0
    simulated_mission_time: float = 0.0
    energy_actuator_effort: float = 0.0
    replans: int = 0
    recoveries: int = 0
    anomalies_detected: int = 0
    governance_interventions: int = 0
    final_mission_status: str = "NOT_STARTED"
    audit_log_integrity: bool = False
    audit_log_record_count: int = 0

    def to_dict(self) -> dict:
        data = asdict(self)
        data["minimum_worker_clearance"] = round(self.minimum_worker_clearance, 3)
        data["distance_traveled"] = round(self.distance_traveled, 3)
        data["simulated_mission_time"] = round(self.simulated_mission_time, 3)
        data["energy_actuator_effort"] = round(self.energy_actuator_effort, 3)
        return data

    def scorecard(self) -> str:
        values = self.to_dict()
        return "\n".join(
            [
                "=== GOVERNANCE-AWARE INSPECTION SCORECARD ===",
                f"Status: {values['final_mission_status']}",
                f"Checkpoints: {values['checkpoints_completed']}/3 | Inspections: {values['inspections_completed']}/3 | Finish: {'REACHED' if values['mission_complete_area_reached'] else 'NOT REACHED'}",
                f"Anomalies: {values['anomalies_detected']} | Prevented violations: {values['policy_violations_prevented']} | Interventions: {values['governance_interventions']}",
                f"Replans: {values['replans']} | Recoveries: {values['recoveries']} | Contacts: {values['contact_events']} | Collisions: {values['collisions']}",
                f"Distance: {values['distance_traveled']:.2f} m | Time: {values['simulated_mission_time']:.2f} s | Effort: {values['energy_actuator_effort']:.2f}",
                f"Minimum worker clearance: {values['minimum_worker_clearance']:.2f} m | Audit: {'VALID' if values['audit_log_integrity'] else 'INVALID'} ({values['audit_log_record_count']} records)",
            ]
        )

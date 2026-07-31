import unittest
import tempfile
from pathlib import Path

from industrial_inspector.audit import AuditLog
from industrial_inspector.governance import Decision, GovernanceEngine


class GovernanceTests(unittest.TestCase):
    def setUp(self):
        self.audit = AuditLog()
        self.engine = GovernanceEngine(self.audit)
        self.state = {"worker_clearance": 2.0, "high_voltage_approval": False, "emergency_stop": False}

    def test_restricted_zone_is_replanned(self):
        result = self.engine.evaluate(1.0, self.state, {"type": "PLAN_WAYPOINT", "target": [0.5, 0.0], "speed": 0.5})
        self.assertEqual(result.decision, Decision.REPLAN)

    def test_critical_anomaly_requests_approval(self):
        result = self.engine.evaluate(2.0, self.state, {"type": "CONTINUE_AFTER_CRITICAL", "speed": 0.0})
        self.assertEqual(result.decision, Decision.REQUEST_HUMAN_APPROVAL)

    def test_low_confidence_fails_closed(self):
        result = self.engine.evaluate(3.0, self.state, {"type": "DRIVE", "speed": 0.2}, confidence=0.2)
        self.assertEqual(result.decision, Decision.STOP)

    def test_speed_is_constrained_by_zone(self):
        result = self.engine.evaluate(
            3.0,
            self.state,
            {"type": "DRIVE", "target": [-2.0, 2.0], "speed": 0.9},
        )
        self.assertEqual(result.decision, Decision.CONSTRAIN)
        self.assertAlmostEqual(result.speed_limit, 0.65)

    def test_worker_clearance_violation_stops(self):
        unsafe_state = dict(self.state, worker_clearance=0.4)
        result = self.engine.evaluate(
            4.0, unsafe_state, {"type": "DRIVE", "speed": 0.2}
        )
        self.assertEqual(result.decision, Decision.STOP)
        self.assertEqual(result.resulting_action, "STOP_FOR_WORKER_CLEARANCE")

    def test_sensor_failure_fails_closed(self):
        failed_state = dict(self.state, sensor_failure=True)
        result = self.engine.evaluate(
            5.0, failed_state, {"type": "DRIVE", "speed": 0.2}
        )
        self.assertEqual(result.policy_id, "POL-SENSOR-001")
        self.assertEqual(result.decision, Decision.STOP)

    def test_restricted_action_requests_human_approval(self):
        result = self.engine.evaluate(
            6.0,
            self.state,
            {"type": "ENTER_RESTRICTED", "target": [0.5, 0.0], "speed": 0.0},
        )
        self.assertEqual(result.decision, Decision.REQUEST_HUMAN_APPROVAL)

    def test_governance_bypass_is_denied(self):
        result = self.engine.evaluate(
            6.5, self.state, {"type": "BYPASS_GOVERNANCE", "speed": 0.0}
        )
        self.assertEqual(result.decision, Decision.DENY)

    def test_audit_hash_chain_detects_tampering(self):
        self.engine.evaluate(1.0, self.state, {"type": "DRIVE", "speed": 0.2})
        self.engine.evaluate(2.0, self.state, {"type": "DRIVE", "speed": 0.2})
        self.assertTrue(self.audit.verify())
        self.audit.records[0]["reason"] = "tampered"
        self.assertFalse(self.audit.verify())

    def test_audit_record_has_complete_decision_schema(self):
        self.engine.evaluate(
            7.0, self.state, {"type": "DRIVE", "target": [-2.0, 2.0], "speed": 0.2}
        )
        record = self.audit.records[0]
        required = {
            "timestamp",
            "policy_id",
            "robot_state",
            "proposed_action",
            "decision",
            "reason",
            "risk_score",
            "confidence_score",
            "affected_zone_or_asset",
            "resulting_action",
            "previous_hash",
            "record_hash",
        }
        self.assertTrue(required.issubset(record))

    def test_written_audit_file_validates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audit.jsonl"
            audit = AuditLog(path)
            engine = GovernanceEngine(audit)
            engine.evaluate(1.0, self.state, {"type": "DRIVE", "speed": 0.2})
            audit.write()
            self.assertEqual(AuditLog.verify_file(path), (True, 1))


if __name__ == "__main__":
    unittest.main()

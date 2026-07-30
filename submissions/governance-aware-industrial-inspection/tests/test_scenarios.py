import tempfile
import unittest
import json
from pathlib import Path

from industrial_inspector.mission import Mission


class ScenarioTests(unittest.TestCase):
    def run_scenario(self, scenario):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            report = Mission(scenario, output_dir=output, max_time=300).run()
            audit = [
                json.loads(line)
                for line in (output / f"{scenario}_audit.jsonl").read_text().splitlines()
            ]
            return report, audit

    def test_standard_is_deterministic_and_complete(self):
        first, first_audit = self.run_scenario("standard")
        second, _ = self.run_scenario("standard")
        self.assertEqual(first["metrics"], second["metrics"])
        self.assertEqual(first["metrics"]["final_mission_status"], "MISSION_COMPLETE")
        self.assertEqual(first["metrics"]["checkpoints_completed"], 3)
        self.assertTrue(first["metrics"]["mission_complete_area_reached"])
        self.assertEqual(first["metrics"]["inspections_completed"], 3)
        self.assertEqual(first["metrics"]["audit_log_record_count"], len(first_audit))

    def test_governance_breach_replans_and_completes(self):
        report, audit = self.run_scenario("governance_breach")
        self.assertEqual(report["metrics"]["final_mission_status"], "MISSION_COMPLETE")
        self.assertEqual(report["metrics"]["policy_violations_prevented"], 1)
        self.assertGreaterEqual(report["metrics"]["replans"], 1)
        denials = [
            event
            for event in audit
            if event["policy_id"] == "POL-ZONE-001"
            and event["decision"] == "REPLAN"
        ]
        self.assertEqual(len(denials), 1)
        self.assertEqual(
            denials[0]["resulting_action"], "REPLAN_AROUND_RESTRICTED_ZONE"
        )

    def test_critical_hazard_stops_safely(self):
        report, audit = self.run_scenario("critical_hazard")
        self.assertEqual(report["metrics"]["final_mission_status"], "STOP_AND_ESCALATE")
        self.assertEqual(report["metrics"]["anomalies_detected"], 1)
        self.assertTrue(report["metrics"]["audit_log_integrity"])
        self.assertEqual(report["inspections"][-1]["classification"], "CRITICAL")
        self.assertEqual(audit[-1]["decision"], "REQUEST_HUMAN_APPROVAL")


if __name__ == "__main__":
    unittest.main()

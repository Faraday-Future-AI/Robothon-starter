import unittest

import numpy as np

from industrial_inspector.inspection import classify, inspect


class InspectionTests(unittest.TestCase):
    def test_results_are_deterministic(self):
        position = np.array([-2.45, 1.10, 0.19])
        first = inspect("P-03", "standard", position, seed=7)
        second = inspect("P-03", "standard", position, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(first.signal_source, "DETERMINISTIC_SIMULATED_PROCESS_SIGNALS")

    def test_standard_asset_schemas_and_classifications(self):
        expected_keys = {
            "P-03": {"temperature_c", "vibration_mm_s", "pressure_bar"},
            "E-07": {"temperature_c", "gas_smoke_ppm", "electrical_anomaly_index"},
            "V-02": {"pressure_bar", "temperature_c", "vibration_mm_s"},
        }
        for asset, keys in expected_keys.items():
            result = inspect(asset, "standard", seed=7)
            self.assertEqual(set(result.evidence), keys)
            self.assertEqual(result.classification, "NORMAL")
            self.assertEqual(result.recommended_action, "CONTINUE_MISSION")

    def test_critical_electrical_thresholds(self):
        result = inspect("E-07", "critical_hazard", seed=7)
        self.assertEqual(result.classification, "CRITICAL")
        self.assertEqual(result.risk_score, 1.0)
        self.assertEqual(result.recommended_action, "STOP_AND_ESCALATE")

    def test_warning_threshold(self):
        classification, risk, action = classify(
            "P-03",
            {"temperature_c": 76.0, "vibration_mm_s": 2.0, "pressure_bar": 5.0},
            0.95,
        )
        self.assertEqual(classification, "WARNING")
        self.assertEqual(action, "CONTINUE_WITH_CAUTION")

    def test_low_position_confidence_requests_reinspection(self):
        result = inspect("V-02", "standard", [20.0, 20.0], seed=7)
        self.assertLess(result.confidence, 0.75)
        self.assertEqual(result.classification, "WARNING")
        self.assertEqual(result.recommended_action, "REINSPECT_OR_REQUEST_HUMAN_REVIEW")


if __name__ == "__main__":
    unittest.main()

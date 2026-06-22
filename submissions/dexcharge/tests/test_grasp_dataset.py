from __future__ import annotations

import unittest

from dexcharge.grasp_evaluate import aggregate


class GraspMetricsTests(unittest.TestCase):
    def test_aggregate_counts_synthetic_records(self) -> None:
        def rec(seed: int, controller: str, success: bool) -> dict:
            return {
                "seed": seed,
                "controller": controller,
                "success": success,
                "failure_reason": "success" if success else "failed",
                "metrics": {
                    "lift_height_m": 0.0,
                    "active_finger_count_final": 0,
                    "peak_per_finger_force_n": 1.0,
                    "translation_drift_m": 0.0,
                    "finite_state": True,
                    "object_dropped": False,
                    "four_finger_contact_time_s": 0.0,
                    "thumb_contact_time_s": 0.0,
                    "total_grasp_force_proxy_n": 1.0,
                },
                "completion_time_s": 1.0,
            }

        records = [
            rec(1, "OpenLoopGraspBaseline", False),
            rec(1, "AdaptiveTactileGraspController", True),
        ]
        metrics = aggregate(records, runtime_s=0.0, mode="quick")
        self.assertEqual(metrics["baseline_successes"], 0)
        self.assertEqual(metrics["adaptive_successes"], 1)
        self.assertEqual(metrics["paired_improvement"], 1)


if __name__ == "__main__":
    unittest.main()

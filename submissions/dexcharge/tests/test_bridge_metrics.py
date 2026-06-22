from __future__ import annotations

import unittest

from dexcharge import bridge_names
from dexcharge.bridge_evaluate import _aggregate


class BridgeMetricsTests(unittest.TestCase):
    def test_aggregate_counts_synthetic_bridge_records(self) -> None:
        def rec(controller: str, success: bool) -> dict:
            return {
                "seed": 1,
                "controller": controller,
                "success": success,
                "failure_reason": "success" if success else "failed",
                "metrics": {
                    "dropped": False,
                    "peak_per_pad_force_n": 0.0,
                    "peak_total_pad_force_n": 0.0,
                    "peak_connector_socket_force_n": 0.0,
                    "finite_state": True,
                    "insertion_depth_m": 0.032,
                    "lateral_error_m": 0.0,
                    "roll_error_deg": 0.0,
                    "pitch_error_deg": 0.0,
                    "yaw_error_deg": 0.0,
                    "minimum_active_fingers": 4,
                    "minimum_active_fingers_during_insertion": 4,
                    "seated_hold_s": 0.25,
                },
                "command_stream_hash": "a",
                "state_transition_sequence_hash": "b",
            }

        metrics = _aggregate(
            [
                rec(bridge_names.OPEN_LOOP_CONTROLLER, False),
                rec(bridge_names.TACTILE_CONTROLLER, True),
            ],
            "test",
            0.0,
        )
        self.assertEqual(metrics["open_loop_successes"], 0)
        self.assertEqual(metrics["tactile_successes"], 1)
        self.assertEqual(metrics["tactile_only_wins"], 1)


if __name__ == "__main__":
    unittest.main()

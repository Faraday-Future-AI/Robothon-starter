from __future__ import annotations

import unittest

from dexcharge.bridge_episode import load_bridge_config, run_bridge_episode


class BridgeEpisodeTests(unittest.TestCase):
    def test_bridge_episode_is_finite_and_nominal_success(self) -> None:
        row = run_bridge_episode(seed=3001, controller_name="tactile", config=load_bridge_config(), record_telemetry=False)
        self.assertTrue(row["success"])
        self.assertTrue(row["metrics"]["finite_state"])
        self.assertTrue(row["metrics"]["grasp_acquired"])
        self.assertIsNotNone(row["metrics"]["handoff"])
        self.assertEqual(row["failure_reason"], "success")
        self.assertGreaterEqual(row["metrics"]["minimum_active_fingers_during_insertion"], 4)
        self.assertGreaterEqual(row["metrics"]["seated_hold_s"], 0.25)
        self.assertLessEqual(row["metrics"]["peak_connector_socket_force_n"], 120.0)

    def test_bridge_episode_deterministic_failure_record(self) -> None:
        cfg = load_bridge_config()
        a = run_bridge_episode(seed=3001, controller_name="open_loop", config=cfg, record_telemetry=False)
        b = run_bridge_episode(seed=3001, controller_name="open_loop", config=cfg, record_telemetry=False)
        self.assertEqual(a["success"], b["success"])
        self.assertEqual(a["failure_reason"], b["failure_reason"])
        self.assertEqual(a["command_stream_hash"], b["command_stream_hash"])


if __name__ == "__main__":
    unittest.main()

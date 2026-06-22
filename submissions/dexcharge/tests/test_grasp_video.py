from __future__ import annotations

import unittest

from dexcharge.grasp_episode import load_hand_config, nominal_randomization, run_grasp_episode


class GraspEpisodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_hand_config()

    def test_nominal_adaptive_rollout_is_finite_and_free_body(self) -> None:
        record = run_grasp_episode(
            seed=201,
            controller_name="adaptive",
            config=self.config,
            randomization_override=nominal_randomization(201),
            record_telemetry=False,
        )
        self.assertTrue(record["metrics"]["finite_state"])
        self.assertTrue(record["metrics"]["free_body"])
        self.assertFalse(record["metrics"]["has_connector_hand_equality"])
        self.assertEqual(record["forbidden_state_mutation_status"], "PASS")

    def test_no_thumb_negative_control_fails_thumb_requirement(self) -> None:
        record = run_grasp_episode(
            seed=391,
            controller_name="adaptive",
            config=self.config,
            randomization_override=nominal_randomization(391),
            record_telemetry=False,
            negative_control="no_thumb",
        )
        self.assertFalse(record["success"])
        self.assertTrue(record["metrics"]["finite_state"])
        self.assertEqual(record["forbidden_state_mutation_status"], "PASS")


if __name__ == "__main__":
    unittest.main()

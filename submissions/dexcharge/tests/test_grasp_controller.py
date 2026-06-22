from __future__ import annotations

import unittest

import numpy as np

from dexcharge.grasp_controller import AdaptiveTactileGraspController, GraspObservation, RateLimiter
from dexcharge.grasp_episode import load_hand_config


def _obs() -> GraspObservation:
    return GraspObservation(
        time_s=0.0,
        nominal_stage_targets={},
        stage_qpos=(0.0,) * 6,
        stage_qvel=(0.0,) * 6,
        compliance_qpos=(0.0,) * 6,
        compliance_qvel=(0.0,) * 6,
        finger_qpos=(0.0,) * 20,
        finger_qvel=(0.0,) * 20,
        fingertip_touch={"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "little": 0.0},
        palm_touch_n=0.0,
        finger_actuator_force=(0.0,) * 20,
        wrist_force=(0.0, 0.0, 0.0),
        wrist_torque=(0.0, 0.0, 0.0),
        controller_state="HOME",
        contact_persistence={},
        command_history_len=0,
        finite=True,
    )


class GraspControllerTests(unittest.TestCase):
    def test_rate_limiter_bounds_delta(self) -> None:
        limiter = RateLimiter((0.1, 0.2))
        out = limiter.apply(np.array([0.0, 0.0]), np.array([1.0, -1.0]))
        np.testing.assert_allclose(out, np.array([0.1, -0.2]))

    def test_observation_firewall_has_no_evaluator_pose(self) -> None:
        fields = set(GraspObservation.__dataclass_fields__)
        forbidden = {"connector_world_pose", "connector_quaternion", "randomization", "success", "raw_sensordata"}
        self.assertTrue(fields.isdisjoint(forbidden))

    def test_metamorphic_safe_observation_same_action(self) -> None:
        cfg = load_hand_config()["controller"]
        a = AdaptiveTactileGraspController(cfg)
        b = AdaptiveTactileGraspController(cfg)
        cmd_a = a.step(_obs())
        cmd_b = b.step(_obs())
        np.testing.assert_allclose(cmd_a.ctrl, cmd_b.ctrl)
        self.assertEqual(cmd_a.state, cmd_b.state)


if __name__ == "__main__":
    unittest.main()

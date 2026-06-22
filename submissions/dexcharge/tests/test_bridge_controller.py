from __future__ import annotations

import unittest

from dexcharge.bridge_controller import BridgeObservation, HandHeldTactileInsertionController
from dexcharge.bridge_episode import load_bridge_config


def _obs() -> BridgeObservation:
    return BridgeObservation(
        time_s=0.0,
        nominal_socket_task={"min_insertion_depth_m": 0.032},
        stage_qpos=(0.0,) * 6,
        stage_qvel=(0.0,) * 6,
        compliance_qpos=(0.0,) * 6,
        compliance_qvel=(0.0,) * 6,
        fingertip_touch={"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "little": 0.0},
        palm_touch_n=0.0,
        nose_touch={"left": 0.0, "right": 0.0, "top": 0.0, "bottom": 0.0},
        wrist_force=(0.0, 0.0, 0.0),
        wrist_torque=(0.0, 0.0, 0.0),
        actuator_force=(0.0,) * 20,
        controller_state="GRASP_ACQUIRE",
        command_history_len=0,
        finite=True,
    )


class BridgeControllerTests(unittest.TestCase):
    def test_observation_firewall_has_no_evaluator_pose(self) -> None:
        forbidden = {
            "connector_world_pose",
            "socket_world_pose",
            "true_socket_perturbation",
            "evaluator_error",
            "evaluator_success",
            "raw_sensordata",
            "seed_lookup",
        }
        self.assertTrue(set(BridgeObservation.__dataclass_fields__).isdisjoint(forbidden))

    def test_tactile_controller_deterministic_same_observation(self) -> None:
        cfg = load_bridge_config()
        first = HandHeldTactileInsertionController(cfg).step(_obs())
        second = HandHeldTactileInsertionController(cfg).step(_obs())
        self.assertEqual(first.state, second.state)
        self.assertEqual(first.ctrl.tolist(), second.ctrl.tolist())


if __name__ == "__main__":
    unittest.main()

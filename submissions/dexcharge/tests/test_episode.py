from __future__ import annotations

import inspect
import unittest

from dexcharge.config import load_config
from dexcharge.controller import ControllerObservation, RateLimiter
from dexcharge.diagnose import _p, _validate_case
from dexcharge.episode import run_episode
from dexcharge.scene import Perturbation
from dexcharge.validate import scan_forbidden_assignments


class EpisodeTests(unittest.TestCase):
    def test_legal_reset_and_episode_record_shape(self) -> None:
        record = run_episode(seed=101, controller_name="baseline", config=load_config(), record_telemetry=False)
        self.assertEqual(record["seed"], 101)
        self.assertIn("true_perturbation", record)
        self.assertIn("final_metrics", record)
        self.assertTrue(record["finite_state"])
        self.assertFalse(record["forbidden_pose_teleport"])

    def test_baseline_and_tactile_receive_matching_seed(self) -> None:
        cfg = load_config()
        baseline = run_episode(seed=102, controller_name="baseline", config=cfg, record_telemetry=False)
        tactile = run_episode(seed=102, controller_name="tactile", config=cfg, record_telemetry=False)
        self.assertEqual(baseline["seed"], tactile["seed"])
        self.assertEqual(baseline["true_perturbation"], tactile["true_perturbation"])

    def test_controller_observation_has_no_true_perturbation(self) -> None:
        field_names = set(ControllerObservation.__dataclass_fields__)
        forbidden = {"socket_y_m", "socket_z_m", "socket_yaw_rad", "socket_pitch_rad", "true_perturbation"}
        self.assertTrue(field_names.isdisjoint(forbidden))
        source = inspect.getsource(ControllerObservation)
        self.assertNotIn("perturbation", source)

    def test_no_forbidden_post_start_pose_mutation(self) -> None:
        self.assertEqual(scan_forbidden_assignments(), [])

    def test_rate_limiter_bounds_each_axis(self) -> None:
        limiter = RateLimiter((0.1, 0.2, 0.3, 0.4, 0.5, 0.6))
        out = limiter.apply(__import__("numpy").array([0, 0, 0, 0, 0, 0], dtype=float), __import__("numpy").array([1, -1, 1, -1, 1, -1], dtype=float))
        self.assertEqual(tuple(round(float(v), 3) for v in out), (0.1, -0.2, 0.3, -0.4, 0.5, -0.6))

    def test_zero_perturbation_baseline_and_tactile_succeed(self) -> None:
        cfg = load_config()
        zero = Perturbation(seed=0, socket_y_m=0.0, socket_z_m=0.0, socket_yaw_rad=0.0, socket_pitch_rad=0.0)
        baseline = run_episode(seed=0, controller_name="baseline", config=cfg, record_telemetry=False, perturbation_override=zero)
        tactile = run_episode(seed=0, controller_name="tactile", config=cfg, record_telemetry=False, perturbation_override=zero)
        self.assertTrue(baseline["success"], baseline["failure_reason"])
        self.assertTrue(tactile["success"], tactile["failure_reason"])

    def test_diagnostic_modifiers_are_explicitly_validated(self) -> None:
        wrong_key = _validate_case({"name": "wrong", "perturbation": _p(1), "modifier": {"wrong_key": True}})
        forced = _validate_case({"name": "forced", "perturbation": _p(2), "modifier": {"forced_side": "left"}})
        self.assertEqual(wrong_key, {"wrong_key": True})
        self.assertEqual(forced, {"forced_side": "left"})
        with self.assertRaises(ValueError):
            _validate_case({"name": "bad", "perturbation": _p(3), "wrong_key": True})
        with self.assertRaises(ValueError):
            _validate_case({"name": "bad", "perturbation": _p(4), "modifier": {"unused": True}})


if __name__ == "__main__":
    unittest.main()

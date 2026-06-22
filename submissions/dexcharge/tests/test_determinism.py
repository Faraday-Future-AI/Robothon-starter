from __future__ import annotations

import unittest
import json

from dexcharge.config import PROJECT_ROOT, load_config
from dexcharge.evaluate import aggregate
from dexcharge.episode import run_episode


class DeterminismTests(unittest.TestCase):
    def test_replay_same_seed_same_result(self) -> None:
        cfg = load_config()
        a = run_episode(seed=103, controller_name="tactile", config=cfg, record_telemetry=False)
        b = run_episode(seed=103, controller_name="tactile", config=cfg, record_telemetry=False)
        self.assertEqual((a["success"], a["failure_reason"]), (b["success"], b["failure_reason"]))
        self.assertEqual(a["final_metrics"], b["final_metrics"])

    def test_metrics_aggregation_against_synthetic_records(self) -> None:
        template = {
            "final_metrics": {"lateral_error_m": 0.001, "insertion_depth_m": 0.02},
            "peak_contact_force_n": 2.0,
            "completion_time_s": 1.0,
            "recovery_count": 1,
            "sensor_active": True,
            "finite_state": True,
            "config_hash": "abc",
            "failure_reason": "success",
        }
        records = [
            {"seed": 1, "controller": "OpenLoopBaseline", "success": False, **template},
            {"seed": 1, "controller": "BlindTactileController", "success": True, **template},
        ]
        metrics = aggregate(records, runtime_s=0.1, mode="quick")
        self.assertEqual(metrics["baseline_attempts"], 1)
        self.assertEqual(metrics["tactile_successes"], 1)
        self.assertEqual(metrics["paired_improvement"], 1)

    def test_generated_metrics_agree_with_raw_rollouts_when_present(self) -> None:
        metrics_path = PROJECT_ROOT / "outputs" / "phase1_metrics.json"
        rollouts_path = PROJECT_ROOT / "outputs" / "phase1_rollouts.jsonl"
        if not metrics_path.exists() or not rollouts_path.exists():
            self.skipTest("evaluation outputs not generated yet")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        records = [json.loads(line) for line in rollouts_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        tactile = [r for r in records if r["controller"] == "BlindTactileController"]
        baseline = [r for r in records if r["controller"] == "OpenLoopBaseline"]
        self.assertEqual(metrics["tactile_successes"], sum(1 for r in tactile if r["success"]))
        self.assertEqual(metrics["baseline_successes"], sum(1 for r in baseline if r["success"]))


if __name__ == "__main__":
    unittest.main()

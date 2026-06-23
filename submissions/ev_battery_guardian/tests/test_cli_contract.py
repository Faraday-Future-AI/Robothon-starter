import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".runtime_deps"))
sys.path.insert(0, str(ROOT / "src"))


class CliContractTests(unittest.TestCase):
    def test_required_output_contract_is_complete(self):
        from validate_submission import REQUIRED_OUTPUTS

        self.assertEqual(
            set(REQUIRED_OUTPUTS),
            {
                "media/demo.mp4",
                "evaluation_report.json",
                "logs/trajectory.csv",
                "logs/sensor_log.csv",
                "logs/rollout_summary.json",
            },
        )

    def test_run_demo_exports_snapshot_builder(self):
        from run_demo import build_snapshot

        self.assertTrue(callable(build_snapshot))


if __name__ == "__main__":
    unittest.main()

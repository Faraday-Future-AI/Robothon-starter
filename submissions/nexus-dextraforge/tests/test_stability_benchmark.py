import json
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class StabilityBenchmarkTest(unittest.TestCase):
    def test_stability_benchmark_generates_4n_shove_report(self) -> None:
        subprocess.run(["python3", "run_demo.py", "--no-video"], cwd=ROOT, check=True)
        subprocess.run(["python3", "stability_benchmark.py"], cwd=ROOT, check=True)
        report = json.loads((ROOT / "dataset" / "stability_benchmark.json").read_text())

        self.assertIs(report["overall_pass"], True)
        self.assertEqual(report["lateral_shove_n"], 4.0)
        self.assertLessEqual(report["max_lateral_displacement_mm"], 1.2)
        self.assertLessEqual(report["settling_time_s"], 0.75)
        self.assertGreaterEqual(report["load_hold_x"], 9.0)


if __name__ == "__main__":
    unittest.main()

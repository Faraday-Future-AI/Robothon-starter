from __future__ import annotations

import unittest

from dexcharge.phase1_regression import EXPECTED_OUTCOMES


class Phase1RegressionTests(unittest.TestCase):
    def test_expected_phase1b_outcomes_are_frozen(self) -> None:
        self.assertEqual(tuple(EXPECTED_OUTCOMES), tuple(range(101, 117)))
        self.assertEqual(sum(1 for row in EXPECTED_OUTCOMES.values() if row["baseline"]), 4)
        self.assertEqual(sum(1 for row in EXPECTED_OUTCOMES.values() if row["tactile"]), 13)
        failed_tactile = [seed for seed, row in EXPECTED_OUTCOMES.items() if not row["tactile"]]
        self.assertEqual(failed_tactile, [112, 115, 116])


if __name__ == "__main__":
    unittest.main()

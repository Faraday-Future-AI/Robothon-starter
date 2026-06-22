from __future__ import annotations

import unittest

from dexcharge.phase2b_validate import frozen_source_hash_check


class Phase2AFrozenTests(unittest.TestCase):
    def test_frozen_phase1e_phase2a_sources_unchanged(self) -> None:
        result = frozen_source_hash_check()
        self.assertEqual(result["status"], "PASS")


if __name__ == "__main__":
    unittest.main()

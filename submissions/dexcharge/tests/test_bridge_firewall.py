from __future__ import annotations

import unittest

from dexcharge.phase2b_validate import source_integrity_scan


class BridgeFirewallTests(unittest.TestCase):
    def test_bridge_source_integrity_scan_passes(self) -> None:
        result = source_integrity_scan()
        self.assertEqual(result["status"], "PASS")


if __name__ == "__main__":
    unittest.main()

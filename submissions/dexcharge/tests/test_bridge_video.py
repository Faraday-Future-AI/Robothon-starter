from __future__ import annotations

import json
import unittest

from dexcharge.config import PROJECT_ROOT
from dexcharge.render_bridge_demo import render_bridge_demo


class BridgeVideoTests(unittest.TestCase):
    def test_demo_manifest_is_not_success_claim_when_gates_fail(self) -> None:
        manifest = render_bridge_demo()
        self.assertFalse(manifest["passed"])
        self.assertEqual(manifest["video_validation"], "not-run")
        path = PROJECT_ROOT / "outputs" / "phase2b_demo_manifest.json"
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["status"], manifest["status"])


if __name__ == "__main__":
    unittest.main()

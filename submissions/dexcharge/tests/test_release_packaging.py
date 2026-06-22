from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dexcharge import release


class ReleasePackagingTests(unittest.TestCase):
    def test_core_hash_validation_does_not_need_git_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evidence = root / "evidence"
            source = root / "src" / "behavior.py"
            source.parent.mkdir(parents=True)
            source.write_text("VALUE = 1\n", encoding="utf-8")
            expected = {
                "files": {
                    "src/behavior.py": {
                        "sha256": release._sha256(source),
                    }
                }
            }
            evidence.mkdir()
            expected_path = evidence / "CORE_BEHAVIOR_EXPECTED.json"
            expected_path.write_text(json.dumps(expected), encoding="utf-8")
            with mock.patch.object(release, "PROJECT_ROOT", root), mock.patch.object(release, "EVIDENCE_DIR", evidence), mock.patch.object(release, "CORE_EXPECTED_PATH", expected_path), mock.patch.object(release, "CORE_BEHAVIOR_FILES", ["src/behavior.py"]):
                result = release._core_behavior_validation()
            self.assertEqual(result["status"], "PASS")
            self.assertFalse(result["git_history_required"])

    def test_registration_modes_support_placeholder_and_registered_uuid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zero = "-".join(["0" * 8, "0" * 4, "0" * 4, "0" * 4, "0" * 12])
            (root / "registration.json").write_text(
                json.dumps({"uuid": zero}),
                encoding="utf-8",
            )
            with mock.patch.object(release, "PROJECT_ROOT", root):
                self.assertEqual(release._registration_mode()["registration_mode"], "placeholder_rc")
            registered = "-".join(["11111111", "2222", "4333", "8444", "555555555555"])
            (root / "registration.json").write_text(
                json.dumps({"uuid": registered}),
                encoding="utf-8",
            )
            with mock.patch.object(release, "PROJECT_ROOT", root):
                self.assertEqual(release._registration_mode()["registration_mode"], "registered")

    def test_registration_rejects_malformed_and_required_registered_zero_uuid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "registration.json").write_text(json.dumps({"uuid": "not-a-uuid"}), encoding="utf-8")
            with mock.patch.object(release, "PROJECT_ROOT", root):
                self.assertEqual(release._registration_mode()["status"], "FAIL")
            zero = "-".join(["0" * 8, "0" * 4, "0" * 4, "0" * 4, "0" * 12])
            (root / "registration.json").write_text(
                json.dumps({"uuid": zero}),
                encoding="utf-8",
            )
            with mock.patch.object(release, "PROJECT_ROOT", root):
                self.assertEqual(release._registration_mode(require_registered=True)["status"], "FAIL")

    def test_demo_source_match_mutations_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            metrics = {
                "insertion_depth_m": 0.040,
                "lateral_error_m": 0.001,
                "roll_error_deg": 0.1,
                "pitch_error_deg": 0.2,
                "yaw_error_deg": 0.3,
                "peak_connector_socket_force_n": 2.0,
                "seated_hold_s": 0.322,
                "controller_terminal_state": "SEAT_CONFIRMED",
                "controller_claimed_seat": True,
            }
            canonical = {
                "seed": 301,
                "controller": "HandHeldTactileInsertionController",
                "success": True,
                "failure_reason": "success",
                "hidden_randomization": {"socket_y_m": 0.001},
                "command_stream_hash": "cmd",
                "state_transition_sequence_hash": "state",
                "metrics": metrics,
            }
            record = dict(canonical)

            def write(row: dict) -> None:
                (output / "phase2b_pilot_rollouts.jsonl").write_text(json.dumps(row, sort_keys=True) + "\n", encoding="utf-8")

            with mock.patch.object(release, "OUTPUT_DIR", output):
                write(canonical)
                self.assertEqual(
                    release._source_match_details("phase2b_tactile_seed301", record, "cmd", "state", metrics)["status"],
                    "PASS",
                )
                for key, value in (
                    ("seed", 302),
                    ("success", False),
                    ("hidden_randomization", {"socket_y_m": 0.002}),
                    ("command_stream_hash", "different"),
                ):
                    mutated = dict(canonical)
                    mutated[key] = value
                    write(mutated)
                    self.assertEqual(
                        release._source_match_details("phase2b_tactile_seed301", record, "cmd", "state", metrics)["status"],
                        "FAIL",
                    )
                mutated = dict(canonical)
                mutated["metrics"] = {**metrics, "seated_hold_s": 0.0}
                write(mutated)
                self.assertEqual(
                    release._source_match_details("phase2b_tactile_seed301", record, "cmd", "state", metrics)["status"],
                    "FAIL",
                )


if __name__ == "__main__":
    unittest.main()

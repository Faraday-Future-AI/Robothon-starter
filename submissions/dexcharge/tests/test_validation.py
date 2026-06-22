from __future__ import annotations

import copy
import unittest

from dexcharge.validate import validate_demo_linkage, validate_key_reports


def _metrics() -> dict:
    return {
        "paired_rows": [{"seed": 105, "baseline_success": False, "tactile_success": True}],
        "roll_success_gate_result": {"status": "PASS", "max_roll_error_deg": 2.5},
    }


def _key_geometry() -> dict:
    return {
        "same_geometry_as_normal": True,
        "normal_model_counts": {"ngeom": 29},
        "wrong_key_model_counts": {"ngeom": 29},
        "normal_geom_name_hash": "same",
        "wrong_key_geom_name_hash": "same",
        "added_geom_names": [],
        "removed_geom_names": [],
        "diagnostic_block_geom_names": [],
        "correct_orientation_minimum_geometric_clearance_mm": 8.9,
        "inverted_orientation_geometric_interference_mm": 0.7,
        "wrong_key_blocking_pairs": ["connector_key_rail :: socket_anti_rotation_rib"],
    }


def _key_selectivity() -> dict:
    return {
        "status": "PASS",
        "correct_zero_successes": 3,
        "wrong_zero_successes": 0,
        "cases": [
            {
                "orientation": "wrong_180deg_roll",
                "seed": 1000,
                "insertion_depth_m": 0.030,
                "blocking_contact_pairs": ["connector_key_rail :: socket_anti_rotation_rib"],
                "hard_force_violation": False,
                "finite_state": True,
            }
        ],
    }


def _wrong_key() -> dict:
    return {
        "status": "PASS",
        "task_success": False,
        "insertion_depth_m": 0.030,
        "same_geometry_as_normal": True,
        "blocking_contact_pairs": ["connector_key_rail :: socket_anti_rotation_rib"],
    }


def _source_records() -> list[dict]:
    base_metrics = {
        "insertion_depth_m": 0.020,
        "lateral_error_m": 0.004,
        "roll_error_deg": 0.1,
        "pitch_error_deg": 0.2,
        "yaw_error_deg": 0.3,
    }
    tactile_metrics = {
        "insertion_depth_m": 0.033,
        "lateral_error_m": 0.001,
        "roll_error_deg": 0.1,
        "pitch_error_deg": 0.2,
        "yaw_error_deg": 0.3,
    }
    return [
        {
            "seed": 105,
            "controller": "OpenLoopBaseline",
            "success": False,
            "failure_reason": "insufficient_insertion_depth",
            "final_metrics": base_metrics,
            "peak_contact_force_n": 2.0,
            "recovery_count": 0,
            "final_time_s": 21.0,
            "state_timeline": [{"state": "INSERT", "event": ""}],
            "stage_commands": [{"time_s": 0.0, "ctrl": [0, 0, 0, 0, 0, 0]}],
        },
        {
            "seed": 105,
            "controller": "BlindTactileController",
            "success": True,
            "failure_reason": "success",
            "final_metrics": tactile_metrics,
            "peak_contact_force_n": 3.0,
            "recovery_count": 2,
            "final_time_s": 7.0,
            "state_timeline": [{"state": "COMPLETE", "event": "success"}],
            "stage_commands": [{"time_s": 0.0, "ctrl": [0, 0, 0, 0, 0, 0]}],
        },
    ]


def _demo_records(source: list[dict]) -> dict:
    from dexcharge.validate import _record_hashes

    records = {}
    for key, source_record in (("baseline", source[0]), ("tactile", source[1])):
        hashes = _record_hashes(source_record)
        records[key] = {
            "success": source_record["success"],
            "failure_reason": source_record["failure_reason"],
            "final_metrics": source_record["final_metrics"],
            "peak_contact_force_n": source_record["peak_contact_force_n"],
            "recovery_count": source_record["recovery_count"],
            "state_transition_sequence_hash": hashes["state_transition_sequence_hash"],
            "command_stream_hash": hashes["command_stream_hash"],
            "rendered_terminal_metrics": source_record["final_metrics"],
            "rendered_terminal_simulation_time_s": source_record["final_time_s"],
            "rendered_terminal_outcome": "PASS" if source_record["success"] else "FAIL",
            "source_record_match": "PASS",
        }
    return {"selected_seed": 105, "records": records}


class ValidationMutationTests(unittest.TestCase):
    def test_key_report_mutations_fail(self) -> None:
        self.assertEqual(validate_key_reports(_key_geometry(), _key_selectivity(), _wrong_key(), _metrics()), [])
        missing_pair = copy.deepcopy(_key_geometry())
        missing_pair["wrong_key_blocking_pairs"] = []
        self.assertTrue(any("blocking pair" in failure for failure in validate_key_reports(missing_pair, _key_selectivity(), _wrong_key(), _metrics())))
        roll_ignored = copy.deepcopy(_metrics())
        roll_ignored["roll_success_gate_result"]["max_roll_error_deg"] = 999.0
        self.assertTrue(any("roll" in failure for failure in validate_key_reports(_key_geometry(), _key_selectivity(), _wrong_key(), roll_ignored)))
        hash_changed = copy.deepcopy(_key_geometry())
        hash_changed["wrong_key_geom_name_hash"] = "different"
        self.assertTrue(any("hash" in failure for failure in validate_key_reports(hash_changed, _key_selectivity(), _wrong_key(), _metrics())))

    def test_demo_linkage_mutations_fail(self) -> None:
        source = _source_records()
        manifest = {"selected_seed": 105, "baseline_terminal_outcome": "FAIL", "tactile_terminal_outcome": "PASS", "preterminal_outcome_displayed": False}
        demo = _demo_records(source)
        self.assertEqual(validate_demo_linkage(_metrics(), source, manifest, demo), [])
        altered_outcome = copy.deepcopy(demo)
        altered_outcome["records"]["baseline"]["rendered_terminal_outcome"] = "PASS"
        self.assertTrue(any("baseline" in failure for failure in validate_demo_linkage(_metrics(), source, manifest, altered_outcome)))
        altered_metric = copy.deepcopy(demo)
        altered_metric["records"]["tactile"]["rendered_terminal_metrics"]["insertion_depth_m"] = 0.010
        self.assertTrue(any("terminal metrics" in failure or "rendered_terminal_metrics" in failure for failure in validate_demo_linkage(_metrics(), source, manifest, altered_metric)))


if __name__ == "__main__":
    unittest.main()

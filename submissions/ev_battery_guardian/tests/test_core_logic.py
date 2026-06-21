import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".runtime_deps"))
sys.path.insert(0, str(ROOT / "src"))


class CoreLogicTests(unittest.TestCase):
    def test_scene_loads_and_home_kinematics_match_contract(self):
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "scene.xml"))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        grip_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "grip_site")
        attachment_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
        self.assertAlmostEqual(data.site_xpos[grip_site][2], 0.22, delta=0.01)
        self.assertAlmostEqual(data.site_xpos[attachment_site][2], 0.34, delta=0.01)

    def test_min_jerk_has_exact_endpoints_and_monotonic_progress(self):
        from controller import min_jerk

        samples = [float(min_jerk(t, 0.0, 2.0, 1.0, 3.0)) for t in (0, 0.5, 1, 1.5, 2)]
        self.assertEqual(samples[0], 1.0)
        self.assertEqual(samples[-1], 3.0)
        self.assertEqual(samples, sorted(samples))

    def test_randomization_is_seeded_and_has_one_detectable_hot_cell(self):
        from randomize import sample_parameters, seed_everything

        config = json.loads((ROOT / "configs" / "stress_tests.json").read_text())
        first = sample_parameters(seed_everything(42), config)
        second = sample_parameters(seed_everything(42), config)
        self.assertEqual(first, second)
        hot = first["hot_cell_idx"]
        self.assertGreater(first["temperatures_norm"][hot], 0.7)
        self.assertTrue(all(value < 0.7 for index, value in enumerate(first["temperatures_norm"]) if index != hot))

    def test_gate_evidence_rejects_unmeasured_or_over_force_claims(self):
        from metrics import validate_gate_evidence

        config = json.loads((ROOT / "configs" / "task_config.json").read_text())
        valid = {
            "thermal_scan_correct": {"measured": True, "visited_count": 6, "detected_cell_idx": 2, "hot_cell_idx": 2},
            "approach_hot_cell": {"measured": True, "xy_error_m": 0.01, "z_error_m": 0.01},
            "contact_gated_grasp": {"measured": True, "left_touch_n": 0.5, "right_touch_n": 0.6, "weld_active": True},
            "force_limited_lift": {"measured": True, "cell_height_m": 0.2, "max_grip_force_n": 2.0},
            "quarantine_placement": {"measured": True, "inside": True, "speed_m_s": 0.01},
            "service_latch_opened": {"measured": True, "latch_angle_rad": 0.8},
            "replacement_connector_inserted": {"measured": True, "seat_xy_error_m": 0.01, "seat_z_error_m": 0.01, "speed_m_s": 0.01},
            "self_test_pressed": {"measured": True, "button_depth_m": 0.02, "button_touch_n": 0.8},
        }
        self.assertTrue(all(validate_gate_evidence(valid, config).values()))
        valid["force_limited_lift"]["max_grip_force_n"] = 8.1
        self.assertFalse(validate_gate_evidence(valid, config)["force_limited_lift"])
        valid["force_limited_lift"]["measured"] = False
        self.assertFalse(validate_gate_evidence(valid, config)["force_limited_lift"])

    def test_rollout_aggregation_reports_rates_and_force_summary(self):
        from metrics import SUCCESS_GATE_NAMES, aggregate_rollouts

        passing = {name: True for name in SUCCESS_GATE_NAMES}
        failing = dict(passing)
        failing["self_test_pressed"] = False
        records = [
            {"seed": 42, "task_success": True, "success_gates": passing, "metrics": {"max_force_n": 2.0, "duration_s": 40.0, "connector_seat_error_m": 0.005, "latch_angle_rad": 0.9, "button_depth_m": 0.02}},
            {"seed": 43, "task_success": False, "success_gates": failing, "metrics": {"max_force_n": 3.0, "duration_s": 42.0, "connector_seat_error_m": 0.007, "latch_angle_rad": 0.8, "button_depth_m": 0.0}},
        ]
        summary = aggregate_rollouts(records, base_seed=42, force_limit_n=8.0)
        self.assertEqual(summary["num_rollouts"], 2)
        self.assertEqual(summary["success_count"], 1)
        self.assertEqual(summary["success_rate"], 0.5)
        self.assertEqual(summary["per_gate_pass_rate"]["self_test_pressed"], 0.5)
        self.assertEqual(summary["force"]["max_max_force_n"], 3.0)

    def test_live_weld_capture_preserves_current_relative_position(self):
        import mujoco
        import numpy as np
        from state_machine import capture_live_weld

        model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "scene.xml"))
        data = mujoco.MjData(model)
        cell_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cell_0_joint")
        address = model.jnt_qposadr[cell_joint]
        data.qpos[address : address + 3] = [0.08, -0.04, 0.12]
        mujoco.mj_forward(model, data)
        gripper = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper_base")
        cell = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cell_0")
        expected = data.xmat[gripper].reshape(3, 3).T @ (data.xpos[cell] - data.xpos[gripper])
        equality_id = capture_live_weld(model, data, "weld_cell_0")
        self.assertEqual(data.eq_active[equality_id], 1)
        np.testing.assert_allclose(model.eq_data[equality_id, :3], expected, atol=1e-9)


if __name__ == "__main__":
    unittest.main()

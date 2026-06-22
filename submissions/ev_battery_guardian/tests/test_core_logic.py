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
        np.testing.assert_allclose(model.eq_data[equality_id, :3], [0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(model.eq_data[equality_id, 3:6], expected, atol=1e-9)
        for _ in range(100):
            mujoco.mj_step(model, data)
        self.assertTrue(np.all(np.isfinite(data.qacc)))

    def test_controller_settles_at_home_under_gravity(self):
        import mujoco
        from controller import Controller

        model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "scene.xml"))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        controller = Controller(model, data, ROOT / "configs" / "controller_config.json")
        controller.move_tip_to([0.0, -0.40, 0.24], 1.0, data.time, z_offset=0.22)
        for _ in range(2000):
            controller.step(data.time)
            mujoco.mj_step(model, data)
        self.assertTrue(controller.is_done(data.time))
        self.assertAlmostEqual(controller.get_tip_pos()[2], 0.24, delta=0.006)

    def test_dual_touch_sensors_detect_centered_cell(self):
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "scene.xml"))
        data = mujoco.MjData(model)
        for joint_name, value in (("x_joint", -0.16), ("y_joint", -0.18), ("z_joint", -0.15)):
            joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            data.qpos[model.jnt_qposadr[joint]] = value
        for actuator_name, value in (
            ("act_x", -0.16), ("act_y", -0.18), ("act_z", -0.15),
            ("act_grip_left", 0.018), ("act_grip_right", 0.018),
        ):
            actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_name)
            data.ctrl[actuator] = value
        for _ in range(1500):
            mujoco.mj_step(model, data)
        forces = []
        for sensor_name in ("touch_left", "touch_right"):
            sensor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name)
            forces.append(float(data.sensordata[model.sensor_adr[sensor]]))
        self.assertGreater(forces[0], 0.3)
        self.assertGreater(forces[1], 0.3)

    def test_push_nub_clears_quarantine_front_at_release_pose(self):
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "scene.xml"))
        data = mujoco.MjData(model)
        for joint_name, value in (("x_joint", 0.40), ("y_joint", -0.32), ("z_joint", -0.12)):
            joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            data.qpos[model.jnt_qposadr[joint]] = value
        mujoco.mj_forward(model, data)
        push_nub = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "push_nub")
        front_wall = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "quarantine_front_wall")
        pairs = {
            frozenset((data.contact[index].geom1, data.contact[index].geom2))
            for index in range(data.ncon)
        }
        self.assertNotIn(frozenset((push_nub, front_wall)), pairs)

    def test_release_gripper_command_has_extra_payload_clearance(self):
        import mujoco

        config = json.loads((ROOT / "configs" / "controller_config.json").read_text())
        self.assertGreaterEqual(config["gripper_release_open"], 0.060)
        model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "scene.xml"))
        left_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gripper_joint_left")
        self.assertGreaterEqual(model.jnt_range[left_joint, 1], config["gripper_release_open"])

    def test_released_cell_free_joint_settles_without_divergence(self):
        import mujoco
        import numpy as np

        model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "scene.xml"))
        data = mujoco.MjData(model)
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cell_0_joint")
        address = model.jnt_qposadr[joint]
        dof_address = model.jnt_dofadr[joint]
        data.qpos[address : address + 7] = [0.40, -0.32, 0.084, 1.0, 0.0, 0.0, 0.0]
        data.qvel[dof_address + 4] = 1e-4
        mujoco.mj_forward(model, data)
        for _ in range(1000):
            mujoco.mj_step(model, data)
        position = data.qpos[address : address + 3]
        self.assertTrue(np.all(np.isfinite(data.qpos)))
        self.assertLess(np.linalg.norm(position[:2] - [0.40, -0.32]), 0.03)
        self.assertGreater(position[2], 0.02)


if __name__ == "__main__":
    unittest.main()

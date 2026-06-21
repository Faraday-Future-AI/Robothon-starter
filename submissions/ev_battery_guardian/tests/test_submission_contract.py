import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_UUID = "6ac73abc-62a5-40fc-8033-01fb9ee6b4a1"
SUCCESS_GATES = {
    "thermal_scan_correct",
    "approach_hot_cell",
    "contact_gated_grasp",
    "force_limited_lift",
    "quarantine_placement",
    "service_latch_opened",
    "replacement_connector_inserted",
    "self_test_pressed",
}


class SubmissionContractTests(unittest.TestCase):
    def load_json(self, relative_path):
        return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))

    def test_registration_uuid_is_preserved(self):
        registration = self.load_json("registration.json")
        self.assertEqual(registration["uuid"], EXPECTED_UUID)

    def test_required_dependencies_include_pillow(self):
        requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
        for dependency in ("mujoco", "numpy", "imageio[ffmpeg]", "pillow"):
            self.assertIn(dependency, requirements)

    def test_task_config_has_reachable_physical_thresholds(self):
        config = self.load_json("configs/task_config.json")
        self.assertEqual(config["z_offset"], 0.22)
        self.assertEqual(config["force_limit_n"], 8.0)
        self.assertEqual(config["hot_threshold_norm"], 0.7)
        for point in config["cell_positions"] + list(config["stations"].values()):
            self.assertLessEqual(abs(point[0]), 0.50)
            self.assertLessEqual(abs(point[1]), 0.45)

    def test_controller_config_matches_settling_contract(self):
        config = self.load_json("configs/controller_config.json")
        self.assertEqual(config["position_tolerance"], 0.006)
        self.assertEqual(config["velocity_tolerance"], 0.02)
        self.assertEqual(config["gripper_kp"], 100.0)

    def test_scene_uses_primitives_and_declares_required_names(self):
        root = ET.parse(ROOT / "models/scene.xml").getroot()
        primitive_types = {"plane", "box", "sphere", "capsule", "cylinder", "ellipsoid"}
        geom_types = {geom.get("type", "sphere") for geom in root.iter("geom")}
        self.assertTrue(geom_types <= primitive_types)
        self.assertFalse(any(True for _ in root.iter("mesh")))

        names = {element.get("name") for element in root.iter() if element.get("name")}
        required_names = {
            "x_joint", "y_joint", "z_joint", "gripper_joint_left",
            "gripper_joint_right", "act_x", "act_y", "act_z",
            "act_grip_left", "act_grip_right", "attachment_site",
            "push_nub", "touch_left", "touch_right", "button_press_touch",
            "thermal_probe_pos", "latch_joint", "button_joint", "connector_slot_site",
            "main_cam", "top_cam", "wrist_cam", "weld_connector",
        }
        required_names.update({f"cell_{index}" for index in range(6)})
        required_names.update({f"weld_cell_{index}" for index in range(6)})
        self.assertFalse(required_names - names)

    def test_stress_config_contains_all_randomized_ranges(self):
        config = self.load_json("configs/stress_tests.json")
        self.assertEqual(config["cell_xy_jitter_m"], 0.01)
        self.assertEqual(config["connector_xy_jitter_m"], 0.005)
        self.assertEqual(config["cool_temperature_norm"], [0.05, 0.35])
        self.assertEqual(config["hot_temperature_norm"], [0.85, 1.0])

    def test_gate_schema_is_declared_in_metrics_and_state_machine(self):
        metrics_source = (ROOT / "src/metrics.py").read_text(encoding="utf-8")
        state_machine_source = (ROOT / "src/state_machine.py").read_text(encoding="utf-8")
        for gate in SUCCESS_GATES:
            self.assertIn(gate, metrics_source)
            self.assertIn(gate, state_machine_source)


if __name__ == "__main__":
    unittest.main()

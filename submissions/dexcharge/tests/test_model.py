from __future__ import annotations

import json
import unittest

import mujoco
import numpy as np

from dexcharge import names
from dexcharge.config import PROJECT_ROOT, load_config
from dexcharge.episode import initialize_episode_state
from dexcharge.scene import WRONG_KEY_SCENE, load_model, model_counts, new_data, validate_required_objects
from dexcharge.sensors import finite_state, socket_local_xyz_errors_deg, touch_vector
from dexcharge.scene import id_for
from dexcharge.diagnose import run_directional_touch_calibration, run_wrong_key_negative_control
from dexcharge.keying import run_key_selectivity, variant_structure


class ModelTests(unittest.TestCase):
    def test_mjcf_compiles_and_counts_are_meaningful(self) -> None:
        model = load_model()
        counts = model_counts(model)
        self.assertGreaterEqual(counts["nbody"], 10)
        self.assertGreaterEqual(counts["njnt"], 10)
        self.assertGreaterEqual(counts["ngeom"], 20)
        self.assertEqual(counts["nu"], 6)
        self.assertGreaterEqual(counts["nsensor"], 20)

    def test_required_names_exist(self) -> None:
        model = load_model()
        self.assertEqual(validate_required_objects(model), [])
        for name in names.REQUIRED_CAMERAS:
            self.assertGreaterEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name), 0)

    def test_phase1b_compliance_x_and_wrench_sensors_exist(self) -> None:
        model = load_model()
        joint_id = id_for(model, mujoco.mjtObj.mjOBJ_JOINT, "compliance_x")
        self.assertEqual(int(model.jnt_type[joint_id]), int(mujoco.mjtJoint.mjJNT_SLIDE))
        self.assertGreater(float(model.jnt_stiffness[joint_id]), 0.0)
        actuated = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.actuator_trnid[i][0])) for i in range(model.nu)}
        self.assertNotIn("compliance_x", actuated)
        self.assertGreaterEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "wrist_force"), 0)
        self.assertGreaterEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "wrist_torque"), 0)

    def test_smoke_rollout_is_finite(self) -> None:
        model = load_model()
        data = new_data(model)
        initialize_episode_state(model, data)
        data.ctrl[:] = [0.012, 0.0, 0.0, 0.0, 0.0, 0.0]
        for _ in range(300):
            mujoco.mj_step(model, data)
            self.assertTrue(finite_state(data))

    def test_touch_activation_for_forced_contact(self) -> None:
        model = load_model()
        data = new_data(model)
        initialize_episode_state(model, data)
        data.ctrl[:] = [0.038, 0.014, 0.0, 0.0, 0.0, 0.0]
        active = False
        for _ in range(900):
            mujoco.mj_step(model, data)
            touches = touch_vector(model, data)
            active = active or any(value > 0.001 for value in touches.values())
        self.assertTrue(active)

    def test_registration_uuid_is_valid(self) -> None:
        registration = json.loads((PROJECT_ROOT / "registration.json").read_text(encoding="utf-8"))
        self.assertRegex(registration["uuid"], r"^[0-9a-fA-F-]{36}$")

    def test_small_render_frame_nonblank(self) -> None:
        model = load_model()
        data = new_data(model)
        initialize_episode_state(model, data)
        renderer = mujoco.Renderer(model, width=160, height=96)
        renderer.update_scene(data, camera="overview_cam")
        frame = renderer.render()
        self.assertEqual(frame.shape, (96, 160, 3))
        self.assertGreater(int(np.max(frame)), int(np.min(frame)))

    def test_wrong_key_scene_rotates_connector_about_insertion_axis(self) -> None:
        normal = load_model()
        wrong = load_model(variant=WRONG_KEY_SCENE)
        structure = variant_structure()
        self.assertTrue(structure["same_geometry_as_normal"])
        self.assertEqual(normal.ngeom, wrong.ngeom)
        self.assertEqual(structure["added_geom_names"], [])
        self.assertEqual(structure["removed_geom_names"], [])
        self.assertEqual(structure["diagnostic_block_geom_names"], [])
        normal_data = new_data(normal)
        wrong_data = new_data(wrong)
        initialize_episode_state(normal, normal_data)
        initialize_episode_state(wrong, wrong_data)
        normal_site = id_for(normal, mujoco.mjtObj.mjOBJ_SITE, "connector_frame")
        wrong_site = id_for(wrong, mujoco.mjtObj.mjOBJ_SITE, "connector_frame")
        rel = normal_data.site_xmat[normal_site].reshape(3, 3).T @ wrong_data.site_xmat[wrong_site].reshape(3, 3)
        angle = float(np.arccos(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0)))
        self.assertAlmostEqual(angle, np.pi, places=5)

    def test_wrong_key_negative_control_fails_task(self) -> None:
        result = run_wrong_key_negative_control(load_config())
        self.assertEqual(result["status"], "PASS")
        self.assertFalse(result["task_success"])
        self.assertLess(result["insertion_depth_m"], 0.032)
        self.assertTrue(result["same_geometry_as_normal"])
        self.assertIn("connector_key_rail :: socket_anti_rotation_rib", result["blocking_contact_pairs"])

    def test_key_selectivity_matrix(self) -> None:
        result = run_key_selectivity(load_config())
        self.assertEqual(result["status"], "PASS", result["failure_reasons"])
        self.assertEqual(result["correct_zero_successes"], 3)
        self.assertEqual(result["wrong_zero_successes"], 0)
        self.assertLess(result["wrong_key_max_depth_m"], 0.032)

    def test_socket_local_roll_pitch_yaw_metric(self) -> None:
        def rx(deg: float) -> np.ndarray:
            rad = np.deg2rad(deg)
            c, s = np.cos(rad), np.sin(rad)
            return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)

        def ry(deg: float) -> np.ndarray:
            rad = np.deg2rad(deg)
            c, s = np.cos(rad), np.sin(rad)
            return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)

        def rz(deg: float) -> np.ndarray:
            rad = np.deg2rad(deg)
            c, s = np.cos(rad), np.sin(rad)
            return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)

        identity = np.eye(3)
        for deg in (180.0, -180.0, 5.0, 2.0):
            out = socket_local_xyz_errors_deg(identity, rx(deg))
            self.assertAlmostEqual(abs(out["roll_error_deg"]), abs(deg), places=5)
        self.assertAlmostEqual(socket_local_xyz_errors_deg(identity, ry(5.0))["pitch_error_deg"], 5.0, places=5)
        self.assertAlmostEqual(socket_local_xyz_errors_deg(identity, rz(5.0))["yaw_error_deg"], 5.0, places=5)
        combined = socket_local_xyz_errors_deg(identity, rx(2.0) @ ry(-1.0) @ rz(1.5))
        self.assertAlmostEqual(combined["roll_error_deg"], 2.0, places=5)
        self.assertAlmostEqual(combined["pitch_error_deg"], -1.0, places=5)
        self.assertAlmostEqual(combined["yaw_error_deg"], 1.5, places=5)
        socket = rz(20.0) @ ry(3.0)
        connector = socket @ rx(2.0) @ ry(1.0) @ rz(-1.0)
        shifted = socket_local_xyz_errors_deg(socket, connector)
        self.assertAlmostEqual(shifted["roll_error_deg"], 2.0, places=5)
        self.assertAlmostEqual(shifted["pitch_error_deg"], 1.0, places=5)
        self.assertAlmostEqual(shifted["yaw_error_deg"], -1.0, places=5)

    def test_left_sensor_calibration(self) -> None:
        result = run_directional_touch_calibration("left")
        self.assertEqual(result["status"], "PASS", result["failure_reason"])
        self.assertEqual(result["dominant_sensor"], "left")

    def test_right_sensor_calibration(self) -> None:
        result = run_directional_touch_calibration("right")
        self.assertEqual(result["status"], "PASS", result["failure_reason"])
        self.assertEqual(result["dominant_sensor"], "right")

    def test_top_sensor_calibration(self) -> None:
        result = run_directional_touch_calibration("top")
        self.assertEqual(result["status"], "PASS", result["failure_reason"])
        self.assertEqual(result["dominant_sensor"], "top")

    def test_bottom_sensor_calibration(self) -> None:
        result = run_directional_touch_calibration("bottom")
        self.assertEqual(result["status"], "PASS", result["failure_reason"])
        self.assertEqual(result["dominant_sensor"], "bottom")


if __name__ == "__main__":
    unittest.main()

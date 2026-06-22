from __future__ import annotations

import unittest

import mujoco

from dexcharge import bridge_names
from dexcharge.bridge_model import (
    build_parity_report,
    connector_hand_equality_count,
    load_bridge_model,
    validate_bridge_objects,
)


class BridgeModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = load_bridge_model()

    def test_model_compiles_and_required_objects_exist(self) -> None:
        self.assertEqual(validate_bridge_objects(self.model), [])
        self.assertGreaterEqual(self.model.nsensor, 100)

    def test_free_connector_and_no_equality(self) -> None:
        joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "connector_free")
        self.assertGreaterEqual(joint_id, 0)
        self.assertEqual(self.model.jnt_type[joint_id], mujoco.mjtJoint.mjJNT_FREE)
        self.assertEqual(connector_hand_equality_count(self.model), 0)

    def test_full_phase1e_socket_names_present(self) -> None:
        for name in bridge_names.REQUIRED_SOCKET_GEOMS:
            self.assertGreaterEqual(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name), 0)

    def test_parity_report_passes_static_geometry_checks(self) -> None:
        report = build_parity_report()
        self.assertEqual(report["complete_phase1e_socket_parity"], "PASS")
        self.assertTrue(report["anti_rotation_rib_present"])
        self.assertTrue(report["seating_stops_present"])
        self.assertEqual(report["nose_touch_sensor_count"], 4)


if __name__ == "__main__":
    unittest.main()

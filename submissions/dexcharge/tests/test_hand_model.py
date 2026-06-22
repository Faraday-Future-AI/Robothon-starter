from __future__ import annotations

import unittest

import mujoco

from dexcharge import hand_names
from dexcharge.hand_model import load_hand_model, model_counts, validate_hand_objects


class HandModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = load_hand_model()

    def test_model_compiles_and_required_objects_exist(self) -> None:
        self.assertEqual(validate_hand_objects(self.model), [])
        counts = model_counts(self.model)
        self.assertGreaterEqual(counts["nu"], 26)
        self.assertGreaterEqual(counts["nsensor"], 80)

    def test_twenty_finger_actuators_exist(self) -> None:
        for actuator in hand_names.FINGER_ACTUATORS:
            self.assertGreaterEqual(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator), 0)
        self.assertEqual(len(hand_names.FINGER_ACTUATORS), 20)

    def test_connector_is_free_and_no_equality(self) -> None:
        joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "connector_free")
        self.assertGreaterEqual(joint_id, 0)
        self.assertEqual(self.model.jnt_type[joint_id], mujoco.mjtJoint.mjJNT_FREE)
        self.assertEqual(self.model.neq, 0)


if __name__ == "__main__":
    unittest.main()

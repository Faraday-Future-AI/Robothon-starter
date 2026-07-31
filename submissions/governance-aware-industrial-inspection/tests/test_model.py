import unittest

import numpy as np

from industrial_inspector.simulation import Simulation


class ModelTests(unittest.TestCase):
    def test_model_loads_with_required_depth(self):
        sim = Simulation()
        self.assertGreaterEqual(sim.model.nu, 4)
        self.assertGreaterEqual(sim.model.nsensor, 16)

    def test_actuators_drive_mj_step(self):
        sim = Simulation()
        start = sim.state().position.copy()
        sim.set_drive_velocity(0.4, 0.1)
        sim.step(200)
        self.assertTrue(np.isfinite(sim.data.qpos).all())
        self.assertGreater(sim.data.time, 1.9)
        self.assertGreater(np.linalg.norm(sim.state().position - start), 0.03)


if __name__ == "__main__":
    unittest.main()

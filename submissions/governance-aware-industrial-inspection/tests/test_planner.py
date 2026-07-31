import unittest

import numpy as np

from industrial_inspector.planner import WaypointController, route_for_leg


class PlannerTests(unittest.TestCase):
    def test_heading_controller_advances_toward_aligned_target(self):
        linear, angular, arrived = WaypointController().command(
            np.array([0.0, 0.0, 0.0]), 0.0, np.array([2.0, 0.0]), np.full(5, 10.0)
        )
        self.assertGreater(linear, 0.0)
        self.assertAlmostEqual(angular, 0.0)
        self.assertFalse(arrived)

    def test_governance_breach_route_proposes_restricted_waypoint(self):
        route = route_for_leg("governance_breach", "E-07")
        self.assertTrue(np.allclose(route[0], [0.65, 0.1]))

    def test_front_obstacle_triggers_local_avoidance(self):
        linear, angular, arrived = WaypointController().command(
            np.array([0.0, 0.0, 0.0]),
            0.0,
            np.array([2.0, 0.0]),
            np.array([0.05, 0.8, 0.3, 10.0, 10.0]),
        )
        self.assertEqual(linear, 0.0)
        self.assertGreater(angular, 0.0)
        self.assertFalse(arrived)

    def test_finish_route_ends_at_mission_complete_area(self):
        route = route_for_leg("standard", "MISSION_COMPLETE")
        self.assertTrue(np.allclose(route[-1], [-3.4, -2.85]))


if __name__ == "__main__":
    unittest.main()

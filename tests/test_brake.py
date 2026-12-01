"""brake: the forward speed the depth frame alone allows along the driven trajectory."""
import math
import unittest

import numpy as np

from tinynav.core import brake as b

STRAIGHT = np.c_[np.linspace(0.0, 4.0, 41), np.zeros(41)]      # along +x from the centre
HALF_W, FRONT = 0.25, 0.15


def wall(x, y0=-0.1, y1=0.1, n=20):
    return np.c_[np.full(n, x), np.linspace(y0, y1, n)]


class GapTest(unittest.TestCase):
    def test_a_point_in_the_way_is_its_distance_from_the_nose(self):
        self.assertAlmostEqual(b.path_gap(wall(1.15), STRAIGHT, HALF_W, FRONT), 1.0, places=6)

    def test_beside_the_way_is_no_gap(self):
        side = HALF_W + b.BRAKE_SIDE_M + 0.05
        self.assertEqual(b.path_gap(wall(1.15, side, side + 0.2), STRAIGHT, HALF_W, FRONT), math.inf)

    def test_a_few_stray_points_are_not_a_gap(self):
        self.assertEqual(b.path_gap(wall(1.15, n=b.BRAKE_MIN_POINTS - 1), STRAIGHT, HALF_W, FRONT), math.inf)

    def test_beyond_the_reach_is_not_looked_at(self):
        self.assertEqual(b.path_gap(wall(FRONT + b.BRAKE_REACH_M + 0.3), STRAIGHT, HALF_W, FRONT), math.inf)

    def test_the_way_bends_and_so_does_the_corridor(self):
        # A wall straight ahead of the nose that the trajectory turns away from before it.
        bend = np.r_[np.c_[np.linspace(0, 0.5, 6), np.zeros(6)], np.c_[np.full(20, 0.5), np.linspace(0.1, 2.0, 20)]]
        self.assertEqual(b.path_gap(wall(1.5, -0.3, 0.0), bend, HALF_W, FRONT), math.inf)
        self.assertLess(b.path_gap(np.c_[np.full(20, 0.5), np.linspace(1.5, 1.6, 20)], bend, HALF_W, FRONT), 2.0)

    def test_a_standing_trajectory_is_no_gap(self):
        self.assertEqual(b.path_gap(wall(0.5), np.zeros((10, 2)), HALF_W, FRONT), math.inf)


class SpeedTest(unittest.TestCase):
    def test_stops_short_of_the_gap(self):
        self.assertEqual(b.stopping_speed(b.BRAKE_STOP_M, 0.6), 0.0)
        v = b.stopping_speed(1.2, 0.6)
        self.assertAlmostEqual(v * b.BRAKE_LATENCY_S + v * v / 1.2, 1.2 - b.BRAKE_STOP_M, places=6)

    def test_nothing_in_the_way_is_no_limit(self):
        self.assertEqual(b.Brake(0.6).update(0.0, math.inf, 0.8), math.inf)

    def test_an_oncoming_obstacle_brakes_sooner_than_a_standing_one(self):
        standing, oncoming = b.Brake(0.6), b.Brake(0.6)
        for k in range(5):
            t = 0.1 * k
            v_still = standing.update(t, 2.5 - 0.08 * k, 0.8)        # the robot closing at 0.8
            v_moving = oncoming.update(t, 2.5 - 0.20 * k, 0.8)       # and a person at 1.2
        self.assertGreater(oncoming.closing, 1.5)
        self.assertLess(v_moving, v_still - 0.3)

    def test_a_jump_in_the_gap_is_no_closing_speed(self):
        br = b.Brake(0.6)
        br.update(0.0, 2.5, 0.0)
        br.update(0.1, 1.0, 0.0)
        self.assertEqual(br.closing, 0.0)


class PointsTest(unittest.TestCase):
    def test_only_the_band_is_kept(self):
        K = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]])
        T = np.eye(4)
        T[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
        T[2, 3] = 1.0
        depth = np.full((100, 100), 2.0, np.float32)
        pts = b.depth_points(depth, T, K, 4, -0.5, 0.2)
        self.assertTrue(len(pts))
        self.assertTrue(np.all((pts[:, 2] - 1.0 >= -0.5) & (pts[:, 2] - 1.0 <= 0.2)))
        self.assertTrue(np.allclose(pts[:, 0], 2.0))


if __name__ == '__main__':
    unittest.main()

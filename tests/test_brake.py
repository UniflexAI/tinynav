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


class CautionTest(unittest.TestCase):
    def test_someone_coming_at_it_beside_the_way_slows_it(self):
        side = HALF_W + 0.4                            # beside the trajectory, in the band
        pts = lambda x: wall(x, side, side + 0.2)
        self.assertEqual(b.path_gap(pts(2.0), STRAIGHT, HALF_W, FRONT), math.inf)
        gap = lambda x: b.path_gap(pts(x), STRAIGHT, HALF_W, FRONT, b.BRAKE_CAUTION_SIDE_M)
        c = b.Caution()
        caps = [c.update(0.1 * k, gap(3.0 - 0.15 * k), 0.7) for k in range(6)]   # closing 1.5
        self.assertEqual(caps[0], math.inf)
        self.assertEqual(caps[-1], b.BRAKE_CAUTION_MPS)

    def test_a_wall_alongside_does_not(self):
        c = b.Caution()
        wall_gap = b.path_gap(wall(0.6, HALF_W + 0.3, HALF_W + 0.5), STRAIGHT, HALF_W, FRONT,
                              b.BRAKE_CAUTION_SIDE_M)
        caps = [c.update(0.1 * k, wall_gap, 0.7) for k in range(10)]
        self.assertTrue(all(v == math.inf for v in caps))

    def test_what_it_drives_up_to_does_not_either(self):
        c = b.Caution()
        caps = [c.update(0.1 * k, 2.5 - 0.07 * k, 0.7) for k in range(10)]   # closing 0.7
        self.assertTrue(all(v == math.inf for v in caps))

    def test_a_gap_that_jumps_is_not_someone_coming(self):
        # A wall coming into the band as the trajectory bends: one jump, then nothing moves.
        c = b.Caution()
        caps = [c.update(0.1 * k, g, 0.5) for k, g in enumerate([1.6, 1.0, 0.95, 0.9, 0.85, 0.8])]
        self.assertTrue(all(v == math.inf for v in caps), caps)

    def test_one_frame_oncoming_is_not_enough(self):
        c = b.Caution()
        caps = [c.update(0.1 * k, g, 0.5) for k, g in enumerate([2.0, 1.8, 1.75, 1.70, 1.65])]
        self.assertTrue(all(v == math.inf for v in caps), caps)

    def test_it_holds_then_lets_go(self):
        c = b.Caution()
        for k in range(4):
            c.update(0.1 * k, 2.5 - 0.2 * k, 0.5)
        self.assertEqual(c.update(0.4 + b.BRAKE_CAUTION_HOLD_S - 0.2, math.inf, 0.5), b.BRAKE_CAUTION_MPS)
        self.assertEqual(c.update(0.4 + b.BRAKE_CAUTION_HOLD_S + 0.1, math.inf, 0.5), math.inf)

    def test_both_widths_come_from_one_pass(self):
        pts = np.r_[wall(1.15), wall(0.8, HALF_W + 0.3, HALF_W + 0.4)]
        narrow, wide = b.path_gaps(pts, STRAIGHT, HALF_W, FRONT, (b.BRAKE_SIDE_M, b.BRAKE_CAUTION_SIDE_M))
        self.assertAlmostEqual(narrow, 1.0, places=6)
        self.assertAlmostEqual(wide, 0.8 - FRONT, places=6)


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

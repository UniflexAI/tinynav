import unittest

from tinynav.platforms.direction_mpc import DirectionMPC


class DirectionTests(unittest.TestCase):
    def setUp(self):
        self.control = DirectionMPC()

    def test_single_reverse_blip_and_recovery(self):
        requests = [0.5, -0.3, 0.5, 0.5, 0.5]
        outputs = [self.control.step(speed, 0.2) for speed in requests]
        self.assertEqual(outputs[1:3], [(0.0, 0.0)] * 2)
        self.assertAlmostEqual(outputs[3][0], 0.3)
        self.assertAlmostEqual(outputs[4][0], 0.42)

    def test_sustained_reverse_preserves_curvature(self):
        self.control.step(0.6, 0.2)
        self.assertEqual(self.control.step(-0.3, 0.1), (0.0, 0.0))
        for _ in range(20):
            speed, yaw = self.control.step(-0.3, 0.1)
            self.assertGreaterEqual(speed, -0.3)
            self.assertLess(speed, 0.0)
            self.assertAlmostEqual(yaw / speed, -1 / 3)
        self.assertAlmostEqual(speed, -0.3)

    def test_alternating_paths_do_not_restart_motion(self):
        self.control.step(-0.3, 0.0)
        for speed in [0.4, -0.3] * 5:
            self.assertEqual(self.control.step(speed, 0.4), (0.0, 0.0))

    def test_lower_limit_stop_and_pivot_are_immediate(self):
        self.control.step(0.8, 0.1)
        self.assertEqual(self.control.step(0.2, 0.3), (0.2, 0.3))
        self.assertEqual(self.control.step(0.0, 0.0), (0.0, 0.0))
        self.assertEqual(self.control.step(0.0, -0.4), (0.0, -0.4))
        self.assertAlmostEqual(self.control.step(-0.5, 0.0)[0], -0.3)

    def test_pivot_with_transform_noise(self):
        self.control.step(0.5, 0.0)
        self.assertEqual(self.control.step(-1e-15, 0.3), (0.0, 0.3))

    def test_invalid_request_clears_history(self):
        for invalid in [float('nan'), float('inf'), -float('inf')]:
            self.control.step(0.4, 0.0)
            self.assertEqual(self.control.step(invalid, 0.1), (0.0, 0.0))
            self.assertEqual(self.control.step(0.3, invalid), (0.0, 0.0))
            self.assertAlmostEqual(self.control.step(-0.5, 0.0)[0], -0.3)

    def test_matches_bounded_two_move_search(self):
        for sign in [-1, 1]:
            for initial in [0.0, 0.2, 0.8]:
                control = DirectionMPC()
                prev, _ = control.step(sign * initial, 0.0)
                for target in [0.5, 0.1, 0.3]:
                    r = sign * target
                    u, _ = control.step(r, 0.0)
                    v = (r + u) / 2

                    def cost(x, y):
                        return (x-r)**2 + (y-r)**2 + (x-prev)**2 + (y-x)**2

                    grid = [r * i / 50 for i in range(51)]
                    self.assertLessEqual(cost(u, v), min(cost(x, y) for x in grid for y in grid) + 1e-12)
                    prev = u


if __name__ == '__main__':
    unittest.main()

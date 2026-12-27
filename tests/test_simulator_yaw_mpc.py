import math
import unittest

from tinynav.platforms.simulator_yaw_mpc import SimulatorYawMPC


class TestSimulatorYawMPC(unittest.TestCase):
    RATE = 0.75 / 7
    STEP = 100_000_000

    def setUp(self):
        self.mpc = SimulatorYawMPC(0.75)

    def test_two_step_objective(self):
        # Given a small measured lag, independently check the minimum by a grid search.
        self.mpc.update(0, 0.0, 0.5, 0.0)
        u = self.mpc.update(self.STEP, -0.002, 0.5, self.RATE)

        def cost(w):
            return sum((0.002 + k * 0.1 * (self.RATE - w)) ** 2 for k in (1, 2)) + (0.25 * w) ** 2

        self.assertGreater(u, 0.0)
        self.assertLess(u, self.RATE)
        self.assertLessEqual(cost(u), min(cost(self.RATE * i / 1000) for i in range(1001)))

    def test_uses_actual_interval_between_plans(self):
        for ms in (10, 50, 200, 250):
            with self.subTest(ms=ms):
                self.mpc.reset()
                self.mpc.update(0, 0.0, 0.5, self.RATE)
                dt = ms / 1000
                # The new straight plan starts exactly on the old turn.
                u = self.mpc.update(ms * 1_000_000, self.RATE * dt, 0.5, 0.0)
                self.assertAlmostEqual(u, self.RATE * 0.25**2 / (5 * dt**2 + 0.25**2))

    def test_no_overshoot_or_reversal(self):
        self.mpc.update(0, 0.0, 0.5, self.RATE)
        # A large deficit would ask for more than the previous command.
        self.assertEqual(self.mpc.update(self.STEP, -0.02, 0.5, 0.0), self.RATE)
        self.assertEqual(self.mpc.update(2 * self.STEP, 0.0, 0.5, -self.RATE), -self.RATE)

    def test_straight_plans_clear_a_turn_even_if_heading_does_not_change(self):
        self.mpc.update(0, 0.0, 0.5, self.RATE)
        self.assertGreater(self.mpc.update(self.STEP, 0.0, 0.5, 0.0), 0.0)
        self.assertEqual(self.mpc.update(2 * self.STEP, 0.0, 0.5, 0.0), 0.0)

    def test_small_turn_chatter(self):
        for sign in (-1, 1):
            self.mpc.reset()
            yaw = target = variation = last = 0.0
            for i in range(60):
                rate = sign * self.RATE if i % 2 == 0 else 0.0
                out = self.mpc.update(i * self.STEP, yaw, 0.5, rate)
                self.assertLessEqual(min(last, rate), out)
                self.assertLessEqual(out, max(last, rate))
                variation += abs(out - last)
                yaw += out * 0.1
                target += rate * 0.1
                self.assertLess(abs(target - yaw), 0.02)
                last = out
            self.assertLess(variation + abs(last), 0.5 * 60 * self.RATE)

    def test_wrap_and_epoch(self):
        def turn(start, offset):
            self.mpc.reset()
            self.mpc.update(offset, start, 0.5, self.RATE)
            heading = math.remainder(start + self.RATE * 0.1, math.tau)
            return self.mpc.update(offset + self.STEP, heading, 0.5, 0.0)

        expected = turn(0.0, 0)
        self.assertGreater(expected, 0.0)
        self.assertLess(expected, self.RATE)
        self.assertAlmostEqual(turn(math.pi - 0.001, 1_800_000_000_000_000_000), expected)

    def test_discontinuities_use_the_planner_rate(self):
        for stamp, heading in [(0, 0.0), (-1, 0.0), (1_000_000, 0.0), (300_000_000, 0.0), (self.STEP, 0.5)]:
            with self.subTest(stamp=stamp, heading=heading):
                self.mpc.reset()
                self.mpc.update(0, 0.0, 0.5, self.RATE)
                self.assertEqual(self.mpc.update(stamp, heading, 0.5, 0.0), 0.0)

    def test_stop_reverse_pivot_and_sharp_turn_reset(self):
        for speed, rate in [(0.0, 0.0), (-0.3, 0.0), (0.0, self.RATE), (0.6, 2 * self.RATE)]:
            with self.subTest(speed=speed, rate=rate):
                self.mpc.update(0, 0.0, 0.5, self.RATE)
                self.assertEqual(self.mpc.update(self.STEP, 0.01, speed, rate), rate)
                self.assertEqual(self.mpc.update(2 * self.STEP, 0.02, 0.5, self.RATE), self.RATE)

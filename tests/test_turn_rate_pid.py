"""CPU-only turn loop checks. Run from the repository root with unittest discover."""
import math
import unittest

import numpy as np

from tinynav.platforms.turn_rate_pid import TurnRatePID


def camera(yaw):
    # Arbitrary tilted mounting frame, then a turn about the camera's -Y.
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]]) @ np.array(
        [[c, 0., -s], [0., 1., 0.], [s, 0., c]]
    )


def trial(target, gain, enabled, seconds=6):
    """First-order actuator. Deliberately synthetic, not a hardware calibration."""
    pid = TurnRatePID(0.1, 0.75)
    yaw, actual, command = 3.10, 0., 0.
    errors = []
    for tick in range(60 * seconds):
        t = tick / 60
        if tick % 6 == 0:
            pid.request(target + 1e-15 * (-1) ** (tick // 6))
        if tick % 2 == 0:
            pid.observe(1_798_000_000_000_000_000 + round(t * 1e9), camera(yaw), t)
        if tick % 5 == 0:
            command = pid.command(t) if enabled else target
        actual += (gain * command - actual) * (1. - math.exp(-1 / (60 * 0.14)))
        yaw += actual / 60
        errors.append(abs(target - actual))
    return sum(errors) / len(errors), sum(errors[-60:]) / 60


class TestTurnRatePID(unittest.TestCase):
    def setUp(self):
        self.pid = TurnRatePID(0.1, 0.75)

    def test_lag_and_gain_error_both_directions(self):
        for target in (-0.45, -0.25, 0.25, 0.45):
            for gain in (0.75, 1.25):
                with self.subTest(target=target, gain=gain):
                    baseline = trial(target, gain, False)
                    feedback = trial(target, gain, True)
                    self.assertLess(feedback[0], baseline[0])
                    self.assertLess(feedback[1], 0.25 * baseline[1])

    def test_wraparound_jitter_and_repeated_publish(self):
        self.pid.request(0.4)
        self.pid.observe(0, camera(math.pi - 0.01), 1.)
        self.assertEqual(self.pid.command(1.), 0.)
        self.pid.observe(55_000_000, camera(-math.pi + 0.012), 1.055)
        self.assertAlmostEqual(self.pid.command(1.06), 0.4)
        self.pid.request(0.4 + 1e-14)
        self.assertAlmostEqual(self.pid.command(1.2), 0.4)
        self.assertEqual(self.pid.command(1.31), 0.)

    def test_bad_sample_requires_a_new_interval(self):
        for bad_stamp in (1, 0, -1, 300_000_000):
            self.pid.reset()
            self.pid.request(0.4)
            self.pid.observe(0, camera(0.), 0.)
            self.pid.observe(50_000_000, camera(0.01), 0.05)
            self.assertEqual(self.pid.command(0.05), 0.4)
            self.pid.observe(50_000_000 + bad_stamp, camera(0.02), 0.10)
            self.assertEqual(self.pid.command(0.11), 0.)

    def test_pose_jump_is_not_integrated(self):
        self.pid.request(-0.4)
        self.pid.observe(0, camera(0.), 0.)
        self.pid.observe(50_000_000, camera(1.2), 0.05)
        self.assertEqual(self.pid.command(0.05), 0.)

    def test_integrator_and_sign_reset(self):
        self.pid.request(0.7)
        for i in range(80):
            self.pid.observe(i * 50_000_000, camera(0.), i * 0.05)
            self.assertLessEqual(self.pid.command(i * 0.05), 0.75)
        self.pid.request(-0.4)
        self.assertEqual(self.pid.command(4.), 0.)
        self.pid.observe(4_000_000_000, camera(0.), 4.)
        self.pid.observe(4_050_000_000, camera(-0.02), 4.05)
        self.assertAlmostEqual(self.pid.command(4.05), -0.4)
        self.pid.reset()
        self.assertIsNone(self.pid.target)
        self.assertEqual(self.pid.command(4.06), 0.)

    def test_no_windup_after_saturation(self):
        self.pid.request(0.75)
        for i in range(100):
            self.pid.observe(i * 50_000_000, camera(0.), i * 0.05)
        for i in range(1, 81):
            self.pid.observe((99 + i) * 50_000_000, camera(0.8 * i * 0.05), (99 + i) * 0.05)
        self.assertLess(self.pid.command(8.96), 0.73)

    def test_hold_minimum_and_output_limits(self):
        for target in (0., -0.08, 0.08, math.nan):
            self.pid.request(target)
            self.pid.observe(0, camera(0.), 0.)
            self.pid.observe(50_000_000, camera(0.), 0.05)
            self.assertEqual(self.pid.command(0.05), 0.)
        for sign in (-1, 1):
            self.pid.request(sign * 0.1)
            self.pid.observe(0, camera(0.), 0.)
            self.pid.observe(50_000_000, camera(sign * 0.06), 0.05)
            self.assertAlmostEqual(self.pid.command(0.05), sign * 0.1)

    def test_invalid_gain(self):
        for value in (-1., math.nan, math.inf):
            with self.assertRaises(ValueError):
                TurnRatePID(0.1, 0.75, ki=value)

    def test_replans_retain_measurements_but_drop_previous_correction(self):
        for sign in (-1, 1):
            self.pid.reset()
            self.pid.request(sign * 0.45)
            for i in range(20):
                self.pid.observe(i * 50_000_000, camera(sign * i * 0.0125), i / 20)
            self.assertGreater(abs(self.pid.command(0.95)), 0.45)
            self.pid.request(sign * 0.32)
            self.assertAlmostEqual(self.pid.command(0.96), sign * 0.32)
            self.pid.request(sign * 0.43)
            self.assertAlmostEqual(self.pid.command(1.0), sign * 0.43)
            # Changing targets must never renew the odometry freshness deadline.
            self.pid.request(sign * 0.37)
            self.assertEqual(self.pid.command(1.21), 0.)

    def test_replans_need_a_valid_interval_after_a_fault_or_stop(self):
        self.pid.request(0.32)
        self.pid.observe(0, camera(0.), 0.)
        self.pid.request(0.43)
        self.assertEqual(self.pid.command(0.01), 0.)
        self.pid.observe(100_000_000, camera(0.03), 0.1)
        self.assertAlmostEqual(self.pid.command(0.1), 0.43)
        self.pid.observe(100_000_000, camera(0.03), 0.12)
        self.pid.request(0.32)
        self.assertEqual(self.pid.command(0.13), 0.)
        self.pid.request(0.)
        self.pid.request(0.45)
        self.pid.observe(200_000_000, camera(0.06), 0.2)
        self.assertEqual(self.pid.command(0.21), 0.)

    def test_timestamp_jitter_and_angle_noise(self):
        for direction in (1, -1):
            self.pid.reset()
            self.pid.request(direction * 0.45)
            stamp = 0
            for i in range(160):
                stamp += (26, 39, 32, 35)[i % 4] * 1_000_000
                t = stamp * 1e-9
                yaw = 3.1 + direction * 0.36 * t + 0.002 * math.sin(2.7 * i)
                self.pid.observe(1_798_000_000_000_000_000 + stamp, camera(yaw), t)
                value = self.pid.command(t) * direction
                if i:
                    self.assertGreaterEqual(value, 0.25)
                    self.assertLessEqual(value, 0.65)
            self.assertGreater(value, 0.45)


if __name__ == "__main__":
    unittest.main()

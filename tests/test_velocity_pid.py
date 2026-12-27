"""Offline control checks. Run with python -m unittest tests.test_velocity_pid."""

import math
import unittest
from types import SimpleNamespace

from tinynav.platforms.velocity_pid import VelocityPID, body_rates


def odom(quat, velocity, gyro_y):
    q = SimpleNamespace(**dict(zip("xyzw", quat)))
    linear = SimpleNamespace(**dict(zip("xyz", velocity)))
    twist = SimpleNamespace(linear=linear, angular=SimpleNamespace(y=gyro_y))
    return SimpleNamespace(
        pose=SimpleNamespace(pose=SimpleNamespace(orientation=q)),
        twist=SimpleNamespace(twist=twist),
    )


class TestVelocityPID(unittest.TestCase):
    def test_world_velocity_and_camera_gyro(self):
        # The camera looks along world +x. Its sideways offset adds 0.1 m/s.
        s = math.sqrt(0.5)
        msg = odom((0, s, 0, s), (0.6, 2.0, 0.0), -0.5)
        speed, yaw = body_rates(msg, (0.2, 0.0, 0.3))
        self.assertAlmostEqual(speed, 0.5)
        self.assertAlmostEqual(yaw, 0.5)

    def test_invalid_measurements(self):
        for q, speed in [((0, 0, 0, 0), 0.5), ((0, 0, 0, 1), math.nan)]:
            msg = odom(q, (0, 0, speed), 0)
            self.assertIsNone(body_rates(msg, (0, 0, 0)))

    def test_repeated_stamp_does_not_integrate_again(self):
        pid = VelocityPID(0.1, 1.0)
        first = pid.update(0.5, 0.4, 0)
        command = pid.update(0.5, 0.4, 100_000_000)
        for _ in range(10):
            self.assertEqual(pid.update(0.5, 0.4, 100_000_000), command)
        self.assertGreater(command, first)

    def test_stop_sign_change_and_clock_jumps_discard_history(self):
        pid = VelocityPID(0.1, 0.75)
        for stamp in range(0, 500_000_000, 100_000_000):
            pid.update(0.4, 0.3, stamp)
        self.assertEqual(pid.update(-0.4, -0.4, 500_000_000), -0.4)
        self.assertEqual(pid.update(0.0, -0.4, 600_000_000), 0.0)
        self.assertEqual(pid.update(0.05, 0.0, 700_000_000), 0.05)
        for stamp in (2_000_000_000, 0):
            pid.update(0.4, 0.3, 800_000_000)
            pid.update(0.4, 0.3, 900_000_000)
            self.assertEqual(pid.update(0.4, 0.4, stamp), 0.4)

    def test_saturation_does_not_wind_up(self):
        for sign in (1, -1):
            pid = VelocityPID(0.1, 0.75)
            for i in range(100):
                self.assertEqual(pid.update(sign * 0.7, 0.0, i * 100_000_000), sign * 0.75)
            self.assertLess(abs(pid.update(sign * 0.7, sign * 0.72, 10_000_000_000)), 0.7)
            self.assertAlmostEqual(pid.update(sign * 0.4, sign * 5.0, 10_100_000_000), sign * 0.28)

    def test_no_integral_buildup_during_acceleration_limit(self):
        pid = VelocityPID(0.1, 1.0, kp=0.0, kd=0.0)
        for i in range(8):
            cmd = pid.update(0.6, 0.5, i * 100_000_000, previous=0.3, max_step=0.06)
            self.assertEqual(cmd, 0.6)
        self.assertEqual(pid.update(0.6, 0.6, 800_000_000), 0.6)

    def test_old_trim_cannot_pin_a_new_setpoint_at_the_limit(self):
        pid = VelocityPID(0.1, 1.0, kd=0.0)
        for i in range(10):
            pid.update(0.5, 0.4, i * 100_000_000)
        cmd = pid.update(0.99, 1.0, 1_000_000_000)
        self.assertLess(cmd, 1.0)

    def test_velocity_tracking_with_lag_and_gain_error(self):
        for target in (0.5, -0.4):
            for gain in (0.8, 1.2):
                pid = VelocityPID(0.1, 1.0)
                measured = 0.0
                for i in range(120):
                    command = pid.update(target, measured, round(i * 1e9 / 12))
                    measured += (gain * command - measured) / 3
                self.assertAlmostEqual(measured, target, delta=0.002)

"""cmd_vel_control's VioCheck: the VIO's motion against the leg odometry's, and the
controller standing still while the two disagree.

Needs rclpy, so this runs in the device container.
"""
from __future__ import annotations

import time
import unittest

import numpy as np
import rclpy
from geometry_msgs.msg import Twist

from tinynav.platforms.cmd_vel_control import (CmdVelControlNode, VioCheck, VIO_RECOVER_S,
                                               VIO_WINDOW_S)


def _feed(check, t0, t1, vio, leg, vio_hz=20.0, leg_hz=50.0):
    """Both streams from t0 to t1 (s); `vio` / `leg` map t to (x, y, yaw)."""
    for t in np.arange(t0, t1, 1.0 / vio_hz):
        check.vio(t, *vio(t))
    for t in np.arange(t0, t1, 1.0 / leg_hz):
        check.leg(t, *leg(t))


def _spin(w, yaw0=0.0):
    return lambda t: (0.0, 0.0, yaw0 + w * t)


class VioCheckTest(unittest.TestCase):

    def test_a_spin_both_see_is_trusted(self):
        c = VioCheck()
        _feed(c, 0.0, 2.0, _spin(1.0, yaw0=3.0), _spin(1.0, yaw0=-1.0))   # own frames differ
        self.assertTrue(c.judge(2.0))

    def test_walking_straight_both_see_is_trusted(self):
        c = VioCheck()
        _feed(c, 0.0, 2.0, lambda t: (5.0 - 0.5 * t, 1.0, np.pi), lambda t: (0.5 * t, 0.0, 0.0))
        self.assertTrue(c.judge(2.0))

    def test_a_vio_spinning_faster_than_the_body_is_not(self):
        # The fall of 2026-11-19: the VIO said 140 deg/s while the body was told 57.
        c = VioCheck()
        _feed(c, 0.0, 2.0, _spin(np.radians(140)), _spin(1.0))
        self.assertFalse(c.judge(2.0))
        self.assertGreater(np.degrees(c.disagreement[0]), 12.0)

    def test_a_vio_jump_is_not_and_it_recovers_once_they_agree_long_enough(self):
        c = VioCheck()
        jump = lambda t: (0.5 * t + (0.6 if t >= 1.0 else 0.0), 0.0, 0.0)
        walk = lambda t: (0.5 * t, 0.0, 0.0)
        _feed(c, 0.0, 1.1, jump, walk)
        self.assertFalse(c.judge(1.1))
        self.assertGreater(c.disagreement[1], 0.5)
        # Past the window the steps agree again, the pose still 0.6 m off: that is not judged.
        _feed(c, 1.1, 1.1 + VIO_WINDOW_S + 0.05, jump, walk)
        t = 1.1 + VIO_WINDOW_S + 0.05
        self.assertFalse(c.judge(t))
        _feed(c, t, t + VIO_RECOVER_S + 0.1, jump, walk)
        self.assertTrue(c.judge(t + VIO_RECOVER_S + 0.1))

    def test_without_leg_odometry_it_stands_aside(self):
        c = VioCheck()
        for t in np.arange(0.0, 2.0, 0.05):
            c.vio(t, 0.0, 0.0, 3.0 * t)
        self.assertTrue(c.judge(2.0))

    def test_stale_leg_odometry_is_no_reference(self):
        c = VioCheck()
        _feed(c, 0.0, 1.0, _spin(np.radians(140)), _spin(1.0))
        self.assertFalse(c.judge(1.0))
        for t in np.arange(1.0, 2.0, 0.05):
            c.vio(t, 0.0, 0.0, 3.0 * t)
        self.assertTrue(c.judge(2.0))


class StandsStillTest(unittest.TestCase):
    """The node: told to turn in place on a dense trajectory, it sends a stop instead
    while the VIO is off the leg odometry."""

    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        from tests.test_scan import TrackTest
        self.c = CmdVelControlNode()
        self.c.frozen_pub.publish = lambda m: None
        self.sent: list[Twist] = []
        self.c.cmd_pub.publish = self.sent.append
        self.c._nav_active = True
        self.c._paused = False
        TrackTest._robot(self, 0.0, 0.0, 0.0)
        TrackTest._dense(self, [[0.0, 0.03 * k] for k in range(31)], [np.pi / 2] * 31)

    def tearDown(self):
        self.c.destroy_node()

    def _tick(self):
        self.c.last_cmd_pub_time = time.monotonic() - 1.0 / 12.0
        self.c.cmd_timer_callback()
        return self.sent[-1]

    def test_it_turns_while_they_agree(self):
        now = time.monotonic()
        _feed(self.c.vio_check, now - 1.0, now, _spin(0.0), _spin(0.0))
        self.assertGreater(self._tick().angular.z, 0.5)

    def test_it_stops_while_they_do_not(self):
        now = time.monotonic()
        _feed(self.c.vio_check, now - 1.0, now, _spin(2.4), _spin(1.0))
        cmd = self._tick()
        self.assertEqual((cmd.linear.x, cmd.linear.y, cmd.angular.z), (0.0, 0.0, 0.0))


if __name__ == '__main__':
    unittest.main()

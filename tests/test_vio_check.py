"""cmd_vel_control's VioCheck: the VIO's motion against the leg odometry's, and the
controller driving on the legs while the two disagree; and `_gentle`, what the chassis gets
of the SCAN controller's command.

Needs rclpy, so this runs in the device container.
"""
from __future__ import annotations

import time
import unittest

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool

from tests import test_scan

from tinynav.platforms.cmd_vel_control import (CmdVelControlNode, DEAD_RECKON_MOVE_S, SCAN_SPIN_ACC,
                                               VioCheck, VIO_RECOVER_S, VIO_WINDOW_S)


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

    def test_legs_lagging_the_vio_are_measured_over_the_same_span(self):
        # 0.22 s behind at 1.2 rad/s: 15 deg of turn the VIO has seen and the legs not yet.
        c = VioCheck()
        for t in np.arange(0.0, 2.0, 0.05):
            c.vio(t, 0.0, 0.0, 1.2 * t)
        for t in np.arange(0.0, 1.75, 0.02):
            c.leg(t, 0.0, 0.0, 1.2 * t)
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

    def test_stale_leg_odometry_keeps_the_verdict(self):
        c = VioCheck()
        _feed(c, 0.0, 1.0, _spin(np.radians(140)), _spin(1.0))
        self.assertFalse(c.judge(1.0))
        for t in np.arange(1.0, 2.0, 0.05):
            c.vio(t, 0.0, 0.0, 3.0 * t)
        self.assertFalse(c.judge(2.0))
        self.assertIsNone(c.dead_reckoned(2.0))


class DeadReckonTest(unittest.TestCase):

    def test_trusted_there_is_none(self):
        c = VioCheck()
        _feed(c, 0.0, 2.0, _spin(1.0), _spin(1.0))
        c.judge(2.0)
        self.assertIsNone(c.dead_reckoned(2.0))

    def test_past_a_jump_it_is_where_the_vio_would_have_been(self):
        # The VIO's frame faces +y where the legs' faces +x: walking 0.5 m/s, the VIO jumps
        # 0.6 m sideways at 1 s. Dead reckoned, the robot is on the VIO's path without it.
        c = VioCheck()
        vio = lambda t: (2.0, 1.0 + 0.5 * t, np.pi / 2) if t < 1.0 else (2.6, 1.0 + 0.5 * t, np.pi / 2)
        leg = lambda t: (0.5 * t, 0.0, 0.0)
        _feed(c, 0.0, 1.1, vio, leg)
        self.assertFalse(c.judge(1.1))
        _feed(c, 1.1, 1.6, vio, leg)
        c.judge(1.6)
        x, y, yaw = c.dead_reckoned(1.6)
        t = c._leg[-1][0]
        np.testing.assert_allclose([x, y, yaw], [2.0, 1.0 + 0.5 * t, np.pi / 2], atol=1e-6)

    def test_turning_it_turns_as_the_legs_do(self):
        c = VioCheck()
        _feed(c, 0.0, 1.0, _spin(np.radians(140)), _spin(1.0, yaw0=0.5))
        self.assertFalse(c.judge(1.0))
        _, (_, _, anchor_vio_yaw), (_, _, anchor_leg_yaw) = c._anchor
        _, _, yaw = c.dead_reckoned(1.0)
        self.assertAlmostEqual(yaw, anchor_vio_yaw + c._leg[-1][3] - anchor_leg_yaw, places=6)


class DrivesOnTheLegsTest(unittest.TestCase):
    """The node, while the VIO is off the leg odometry: the dense trajectory it had, tracked
    on the legs for DEAD_RECKON_MOVE_S and then turned to only; a stop when it had none."""

    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.c = CmdVelControlNode()
        self.c.frozen_pub.publish = lambda m: None
        self.sent: list[Twist] = []
        self.c.cmd_pub.publish = self.sent.append
        self.c._gentle = lambda cmd, dt: cmd          # the controller's own command (GentleTest)
        self.c._nav_active = True
        self.c._paused = False
        test_scan.TrackTest._robot(self, 0.0, 0.0, 0.0)
        self._plan([[0.0, 0.03 * k] for k in range(31)], [np.pi / 2] * 31)       # turn in place

    def tearDown(self):
        self.c.destroy_node()

    def _plan(self, xy, heads, ago=0.5):
        """A dense trajectory, received `ago` s back: before the VIO's last right moment."""
        test_scan.TrackTest._dense(self, xy, heads)
        d = self.c.dense[:2] + (time.monotonic() - ago,)
        self.c.dense, self.c._denses = d, self.c._denses[:-1] + [d]

    def _along_x(self, y=0.0, ago=0.5):
        self._plan([[0.03 * k, y] for k in range(31)], [0.0] * 31, ago)       # 0.3 m/s

    def _tick(self):
        self.c.last_cmd_pub_time = time.monotonic() - 1.0 / 12.0
        self.c.cmd_timer_callback()
        return self.sent[-1]

    def _jump(self, dy=0.6):
        """The VIO jumps `dy` sideways 0.15 s ago; the legs stand at the origin."""
        test_scan.TrackTest._robot(self, 0.0, dy, 0.0)
        now = time.monotonic()
        _feed(self.c.vio_check, now - 1.0, now,
              lambda t: (0.0, dy if t > now - 0.15 else 0.0, 0.0), _spin(0.0))

    def test_it_turns_while_they_agree(self):
        now = time.monotonic()
        _feed(self.c.vio_check, now - 1.0, now, _spin(0.0), _spin(0.0))
        self.assertGreater(self._tick().angular.z, 0.5 * self.c.scan_max_vyaw)

    def test_it_finishes_the_turn_in_place_on_the_legs(self):
        self._jump()
        cmd = self._tick()
        self.assertFalse(self.c.vio_check.trusted)
        self.assertEqual((cmd.linear.x, cmd.linear.y), (0.0, 0.0))
        self.assertGreater(cmd.angular.z, 0.5 * self.c.scan_max_vyaw)

    def test_it_drives_on_where_the_legs_say_not_the_vio(self):
        self._along_x()
        self._jump()
        cmd = self._tick()
        self.assertGreater(cmd.linear.x, 0.25)
        self.assertAlmostEqual(cmd.linear.y, 0.0, delta=0.02)    # the VIO's 0.6 m is not chased

    def test_it_holds_the_trajectory_planned_before_the_vio_went_wrong(self):
        self._along_x()
        held = self.c.dense
        self._jump()
        self._along_x(y=0.6, ago=0.05)                            # planned from the jumped pose
        cmd = self._tick()
        self.assertIs(self.c.dense, held)
        self.assertAlmostEqual(cmd.linear.y, 0.0, delta=0.02)

    def test_past_its_budget_it_moves_no_further(self):
        self._along_x()
        self._jump()
        self._tick()
        self.c.vio_check.untrusted_since -= DEAD_RECKON_MOVE_S
        cmd = self._tick()
        self.assertEqual((cmd.linear.x, cmd.linear.y), (0.0, 0.0))

    def test_a_trajectory_planned_meanwhile_is_not_driven(self):
        self._along_x()
        self._jump()
        self._tick()
        held = self.c.dense
        test_scan.TrackTest._dense(self, [[0.0, -0.03 * k] for k in range(31)], [-np.pi / 2] * 31)
        self.assertIs(self.c.dense, held)

    def test_with_no_fresh_trajectory_it_stops(self):
        self._along_x(ago=10.0)
        self._jump()
        cmd = self._tick()
        self.assertEqual((cmd.linear.x, cmd.linear.y, cmd.angular.z), (0.0, 0.0, 0.0))

    def test_nav_stopping_drops_what_it_held(self):
        self._along_x()
        self._jump()
        self._tick()
        self.c._on_nav_active(Bool(data=False))
        self.c._on_nav_active(Bool(data=True))
        cmd = self._tick()
        self.assertFalse(self.c.vio_check.trusted)
        self.assertEqual((cmd.linear.x, cmd.linear.y, cmd.angular.z), (0.0, 0.0, 0.0))

    def test_legs_going_stale_stop_it(self):
        self._along_x()
        self._jump()
        self._tick()
        self.c.vio_check._leg = [(s[0] - 1.0,) + s[1:] for s in self.c.vio_check._leg]
        cmd = self._tick()
        self.assertEqual((cmd.linear.x, cmd.linear.y, cmd.angular.z), (0.0, 0.0, 0.0))

    def test_it_judges_and_trims_while_nav_is_off(self):
        self.c._nav_active = False
        now = time.monotonic()
        _feed(self.c.vio_check, now - 5.0, now, _spin(0.0), _spin(0.0))
        self.c.cmd_timer_callback()
        self.assertEqual(self.sent, [])
        self.assertLess(len(self.c.vio_check._vio), 3 * VIO_WINDOW_S * 20 + 2)


def _twist(vx=0.0, vy=0.0, w=0.0):
    t = Twist()
    t.linear.x, t.linear.y, t.angular.z = float(vx), float(vy), float(w)
    return t


class GentleTest(unittest.TestCase):
    """`_gentle` from what was sent last (`prev_cmd`), one 1/12 s tick."""

    DT = 1.0 / 12.0

    @classmethod
    def setUpClass(cls):
        rclpy.init()

    @classmethod
    def tearDownClass(cls):
        rclpy.shutdown()

    def setUp(self):
        self.c = CmdVelControlNode()
        self.spin_floor = max(self.c.min_effective_spin_speed, SCAN_SPIN_ACC * self.DT)

    def tearDown(self):
        self.c.destroy_node()

    def _from(self, prev, cmd):
        self.c.prev_cmd = prev
        return self.c._gentle(cmd, self.DT)

    def test_a_turn_starts_at_the_chassis_floor(self):
        self.assertAlmostEqual(self._from(_twist(), _twist(w=-1.0)).angular.z, -self.spin_floor)

    def test_a_turn_spins_up(self):
        self.assertAlmostEqual(self._from(_twist(w=0.5), _twist(w=1.0)).angular.z,
                               0.5 + SCAN_SPIN_ACC * self.DT)

    def test_a_turn_eases_off_at_once(self):
        self.assertAlmostEqual(self._from(_twist(w=1.0), _twist(w=0.2)).angular.z, 0.2)

    def test_a_reversal_starts_from_zero(self):
        self.assertAlmostEqual(self._from(_twist(w=1.0), _twist(w=-1.0)).angular.z, -self.spin_floor)

    def test_a_request_under_the_floor_is_sent_as_asked(self):
        self.assertAlmostEqual(self._from(_twist(), _twist(w=0.05)).angular.z, 0.05)

    def test_turning_flat_out_it_does_not_step_sideways(self):
        self.assertEqual(self._from(_twist(w=1.0), _twist(vy=0.3, w=1.0)).linear.y, 0.0)

    def test_turning_half_as_fast_it_steps_half_as_far_sideways(self):
        w = 0.5 * self.c.scan_max_vyaw
        out = self._from(_twist(vy=0.15, w=w), _twist(vy=0.3, w=w))
        self.assertAlmostEqual(out.linear.y, 0.15)

    def test_speed_builds_at_max_linear_acc(self):
        out = self._from(_twist(vx=0.3, vy=-0.1), _twist(vx=0.6, vy=-0.3))
        self.assertAlmostEqual(out.linear.x, 0.3 + self.c.max_linear_acc * self.DT)
        self.assertAlmostEqual(out.linear.y, -0.1 - self.c.max_linear_acc * self.DT)

    def test_from_rest_forward_starts_at_the_chassis_floor(self):
        out = self._from(_twist(), _twist(vx=0.6, vy=0.3))
        self.assertAlmostEqual(out.linear.x, max(self.c.min_effective_linear_speed,
                                                 self.c.max_linear_acc * self.DT))
        self.assertAlmostEqual(out.linear.y, self.c.max_linear_acc * self.DT)

    def test_it_slows_at_once(self):
        self.assertEqual(self._from(_twist(vx=0.6), _twist(vx=0.2)).linear.x, 0.2)
        self.assertEqual(self._from(_twist(vx=0.6, vy=0.2), _twist()).linear.y, 0.0)

    def test_a_sideways_reversal_builds_from_zero(self):
        out = self._from(_twist(vy=0.1), _twist(vy=-0.3))
        self.assertAlmostEqual(out.linear.y, -self.c.max_linear_acc * self.DT)

    def test_the_timer_sends_it(self):
        sent = []
        self.c.cmd_pub.publish = sent.append
        self.c.frozen_pub.publish = lambda m: None
        self.c._nav_active, self.c._paused = True, False
        test_scan.TrackTest._robot(self, 0.0, 0.0, 0.0)
        test_scan.TrackTest._dense(self, [[0.0, 0.03 * k] for k in range(31)], [np.pi / 2] * 31)
        self.c.last_cmd_pub_time = time.monotonic() - self.DT
        self.c.cmd_timer_callback()
        self.assertAlmostEqual(sent[-1].angular.z, self.spin_floor, delta=0.01)

    def test_held_steady_it_is_what_was_asked(self):
        out = self._from(_twist(vx=0.4, w=0.3), _twist(vx=0.4, w=0.3))
        self.assertEqual((out.linear.x, out.angular.z), (0.4, 0.3))


if __name__ == '__main__':
    unittest.main()

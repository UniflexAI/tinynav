"""Run with python -m unittest tests.test_arc_rate_pid in the Jazzy environment."""
import math
import unittest
from unittest.mock import Mock, patch

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from scipy.spatial.transform import Rotation
from std_msgs.msg import Bool

from tinynav.platforms.arc_rate_pid import ArcRatePID
from tinynav.platforms.cmd_vel_control import CmdVelControlNode


# Camera looking along world +Y so that copying twist.linear.x would be wrong.
CAMERA = Rotation.from_euler('x', -math.pi / 2)


def odometry(ns, speed, yaw):
    msg = Odometry()
    msg.header.frame_id = 'world'
    msg.child_frame_id = 'camera'
    msg.header.stamp = rclpy.time.Time(nanoseconds=ns).to_msg()
    q = msg.pose.pose.orientation
    q.x, q.y, q.z, q.w = CAMERA.as_quat()
    msg.twist.twist.linear.y = float(speed)
    msg.twist.twist.angular.y = -float(yaw)
    return msg


def path(radius, turn):
    msg = Path()
    msg.header.frame_id = 'world'
    for angle in (0.0, turn):
        pose = PoseStamped()
        pose.pose.position.x = -radius * (1.0 - math.cos(angle))
        pose.pose.position.y = radius * math.sin(angle)
        r = Rotation.from_rotvec([0.0, 0.0, angle]) * CAMERA
        q = pose.pose.orientation
        q.x, q.y, q.z, q.w = r.as_quat()
        msg.poses.append(pose)
    return msg


class TestArcRatePID(unittest.TestCase):
    def setUp(self):
        self.pid = ArcRatePID()
        self.pid.set_segment(4 * math.sin(0.25), 0.5)  # 2 m radius

    def test_sample_clock_and_windup(self):
        trim = 0.06 * self.pid.kp
        for i in range(12):
            ns = 1_000_000_000 + 80_000_000 * i
            msg = odometry(ns, 0.6, 0.24)
            self.pid.set_segment(4 * math.sin(0.25), 0.5)
            yaw = self.pid.command(0.6, 0.5, 0.1, msg, ns)
            trim += 0.5 * (0.06 * (self.pid.kp + i * 0.08 * self.pid.ki) - trim)
            self.assertAlmostEqual(yaw, 0.3 + trim)
            self.assertEqual(yaw, self.pid.command(0.6, 0.5, 0.1, msg, ns + 1))
        integral = self.pid.integral
        for i in range(20):
            ns += 80_000_000
            yaw = self.pid.command(1.0, 0.5, 0.1, odometry(ns, 1, 0), ns)
            self.assertEqual(yaw, 0.5)
        self.assertEqual(self.pid.integral, integral)
        self.pid.set_segment(4 * math.sin(0.25), -0.5)
        self.assertEqual(self.pid.integral, 0.0)
        self.assertAlmostEqual(self.pid.command(0.6, -0.5, 0.1, odometry(ns, 0.6, -0.4), ns), -0.23)

    def test_tight_arc_filters_speed_noise_and_discards_old_trim(self):
        self.pid.set_segment(0.5 * math.sin(0.25), 0.5)  # 0.25 m radius
        rates = []
        for i in range(20):
            ns = 1_000_000_000 + i * 80_000_000
            msg = odometry(ns, 0.1 + (-1) ** i * 0.01, 0.4)
            rates.append(self.pid.command(0.1, 0.5, 0.1, msg, ns))
        self.assertLess(np.ptp(rates[5:]), 0.04)
        self.assertAlmostEqual(self.pid.command(0.1, 0.5, 0.1, msg, ns + 200_000_001), 0.4)
        self.assertEqual(self.pid.correction, 0.0)

    def test_bad_feedback_falls_back_to_geometry(self):
        ns = 1_000_000_000
        bad_frame = odometry(ns, 0.4, 0.1)
        bad_frame.child_frame_id = 'base_link'
        bad_q = odometry(ns, 0.4, 0.1)
        bad_q.pose.pose.orientation.x = 0.0
        for msg in (None, bad_q, bad_frame, odometry(ns, math.nan, 0), odometry(ns, 0, math.inf),
                    odometry(0, 0, 0), odometry(ns + 1, 0, 0), odometry(ns - 1, 0, 0),
                    odometry(ns - 300_000_000, 0, 0)):
            self.pid.command(0.6, 0.5, 0.1, odometry(ns, 0.1, 0.4), ns)
            self.assertAlmostEqual(self.pid.command(0.6, 0.5, 0.1, msg, ns), 0.3)
            self.assertIsNone(self.pid.stamp)

    def test_feedback_reduces_error_when_yaw_actuator_overresponds(self):
        def rms(feedback):
            self.pid.reset_feedback()
            rate = distance = angle = 0.0
            errors = []
            for tick in range(1, 37):
                ns = 1_000_000_000 + round(tick * 1e9 / 12)
                msg = odometry(ns, 0.6, rate) if feedback else None
                command = self.pid.command(0.6, 0.5, 0.1, msg, ns)
                rate += 0.5 * (1.2 * command - rate)
                distance += 0.6 / 12
                angle += rate / 12
                errors.append(angle - distance / 2)
            return np.sqrt(np.mean(np.square(errors)))

        self.assertLess(rms(True), 0.6 * rms(False))


class TestControlNode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init(args=[])
        cls.addClassCleanup(rclpy.shutdown)

    def setUp(self):
        self.node = CmdVelControlNode()
        self.addCleanup(self.node.destroy_node)
        self.assertIsNone(self.node.arc_pid)
        self.node.cmd_pub = Mock()
        self.node._on_nav_active(Bool(data=True))
        self.node.pose_callback(odometry(self.node.get_clock().now().nanoseconds, 0, 0))
        self.clock = self.enterContext(patch('tinynav.platforms.cmd_vel_control.time'))
        self.clock.monotonic.return_value = self.node.last_cmd_pub_time

    def tick(self, segment=None, dt=1.0 / 12):
        self.clock.monotonic.return_value += dt
        if segment is not None:
            self.node.path_callback(segment)
        self.node.cmd_timer_callback()
        cmd = self.node.cmd_pub.publish.call_args.args[0]
        return cmd.linear.x, cmd.angular.z

    def test_startup_stale_pause_and_manual_handoff(self):
        arc = path(1.333, 0.75)
        speed, yaw = self.tick(arc)
        self.assertAlmostEqual(yaw, 0.75)
        self.node.arc_pid = ArcRatePID()
        self.node.prev_cmd = Twist()
        v, w = self.tick(arc)
        self.assertEqual(v, speed)
        self.assertAlmostEqual(w, max(v / 1.333, self.node.min_effective_angular_speed))
        self.assertLessEqual(self.tick(dt=0.55)[1], w)
        self.assertIsNone(self.node.arc_pid.stamp)
        self.assertEqual(self.tick(dt=1.0), (0.0, 0.0))
        self.tick(arc)
        self.node._on_paused(Bool(data=True))
        self.assertEqual(self.tick(), (0.0, 0.0))
        self.node._on_paused(Bool(data=False))
        self.tick(arc)
        self.node._on_nav_active(Bool(data=False))
        self.node.cmd_pub.publish.reset_mock()
        self.node.cmd_timer_callback()
        self.node.cmd_pub.publish.assert_not_called()

    def test_turn_in_place_reverse_and_straight_clear_feedback(self):
        self.node.arc_pid = ArcRatePID()
        for x, y, turn, expected in [(0.0, 0.0, 0.5, 0.5), (0.5, 0.0, 0.0, -0.75),
                                     (0.0, -0.3, 0.0, 0.0), (0.0, 0.5, 0.0, 0.0)]:
            self.tick(path(-1.333, -0.75))
            segment = path(0.0, turn)
            p = segment.poses[1].pose.position
            p.x, p.y = x, y
            v, w = self.tick(segment)
            self.assertAlmostEqual(w, expected)
            if y < 0:
                self.assertEqual(v, -0.3)
            self.assertEqual(self.node.arc_pid.curvature, 0.0)

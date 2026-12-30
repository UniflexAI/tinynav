"""Run with python -m unittest tests.test_straight_heading (node tests need ROS 2)."""

import math
import unittest
from importlib.util import find_spec
from unittest.mock import Mock, patch

from tinynav.platforms.straight_heading import StraightHeadingPID


class TestHeadingPID(unittest.TestCase):
    def test_replanning_with_drive_bias(self):
        # 12 Hz control, 8 Hz plans re-anchored to the measured heading on every refresh.
        for bias in (-0.05, 0.0, 0.05):
            pid = StraightHeadingPID(0.1, 0.75)
            heading = rate = offset = 0.0
            for i in range(144):
                now = 10 + i / 12
                if i % 3 != 1:
                    pid.plan(heading, now, now)
                u = pid.update(heading, now, now)
                self.assertTrue(u == 0 or 0.1 <= abs(u) <= 0.2)
                rate += (u + bias - rate) * (1 - math.exp(-1 / 12 / 0.12))
                heading += rate / 12
                offset += 0.5 * math.sin(heading) / 12
            self.assertLess(abs(offset), 0.05)
            if not bias:
                self.assertEqual(offset, 0)

    def test_wrap_and_duplicate_measurement(self):
        pid = StraightHeadingPID(0.1, 0.75)
        pid.plan(math.pi - 0.02, 8, 1)
        self.assertEqual(pid.update(math.pi - 0.02, 8, 1), 0)
        u = pid.update(-math.pi + 0.02, 8.08, 1.08)
        self.assertLess(u, 0)
        self.assertEqual(pid.update(-math.pi + 0.02, 8.08, 1.16), u)
        self.assertEqual(pid.update(-math.pi + 0.02, 8.08, 1.30), 0)

    def test_reject_invalid_feedback(self):
        for heading, stamp in [(0.05, 9.99), (0.05, 10.3), (0.3, 10.08), (math.nan, 10.08)]:
            pid = StraightHeadingPID(0.1, 0.75)
            pid.plan(0.0, 10, 1)
            pid.update(0.0, 10, 1)
            self.assertEqual(pid.update(heading, stamp, 1.08), 0)
            self.assertIsNone(pid.reference)

    def test_platform_floor_above_trim_limit(self):
        pid = StraightHeadingPID(0.3, 0.75)
        pid.plan(0.0, 10, 1)
        pid.update(0.0, 10, 1)
        self.assertEqual(pid.update(0.08, 10.08, 1.08), 0)

    def test_new_course_starts_without_stored_trim(self):
        pid = StraightHeadingPID(0.1, 0.75)
        pid.plan(0.0, 10, 1)
        pid.update(0.0, 10, 1)
        self.assertLess(pid.update(0.04, 10.08, 1.08), 0)
        pid.plan(0.5, 10.16, 1.16)
        self.assertEqual(pid.update(0.5, 10.16, 1.16), 0)
        self.assertEqual(pid.update(0.5, 10.24, 1.24), 0)


@unittest.skipUnless(find_spec('rclpy'), 'requires ROS 2')
class TestControlNode(unittest.TestCase):
    def start_node(self, enabled=True):
        from tinynav.platforms import cmd_vel_control as control

        args = ['--ros-args', '-r', '/cmd_vel:=/test/unused']
        if enabled:
            args += ['-p', 'straight_heading_pid:=true']
        control.rclpy.init(args=args)
        self.addCleanup(control.rclpy.shutdown)
        self.clock = self.enterContext(patch.object(control, 'time'))
        self.clock.monotonic.return_value = 10.0
        self.node = control.CmdVelControlNode()
        self.addCleanup(self.node.destroy_node)
        self.node.cmd_pub = Mock()
        self.node._on_nav_active(control.Bool(data=True))
        self.ros = control
        if enabled and self.node.min_effective_angular_speed > 0.2:
            self.skipTest('platform yaw floor exceeds correction limit')

    def sample(self, yaw, speed=None, turn=0.0):
        from geometry_msgs.msg import PoseStamped
        from scipy.spatial.transform import Rotation

        def pose(angle, distance):
            p = PoseStamped()
            p.pose.position.x = float(distance * math.cos(yaw))
            p.pose.position.y = float(distance * math.sin(yaw))
            matrix = Rotation.from_euler('z', angle).as_matrix() @ self.node.T_robot_to_camera[:3, :3].T
            q = p.pose.orientation
            q.x, q.y, q.z, q.w = Rotation.from_matrix(matrix).as_quat().tolist()
            return p

        self.clock.monotonic.return_value += 1 / 12
        odom = self.ros.Odometry(child_frame_id='camera')
        odom.header.frame_id = 'world'
        t = self.clock.monotonic()
        odom.header.stamp.sec = int(t)
        odom.header.stamp.nanosec = int((t - int(t)) * 1e9)
        odom.pose.pose = pose(yaw, 0.2).pose
        self.node.pose_callback(odom)
        if speed is not None:
            path = self.ros.Path(header=odom.header, poses=[pose(yaw, 0.0), pose(yaw + turn, speed)])
            self.node.path_callback(path)
        self.node.cmd_timer_callback()
        msg = self.node.cmd_pub.publish.call_args.args[0]
        return msg.linear.x, msg.angular.z

    def test_disabled_by_default(self):
        self.start_node(enabled=False)
        self.sample(0, 0.5)
        self.assertEqual(self.sample(0.05)[1], 0)

    def test_heading_between_and_across_plans(self):
        self.start_node()
        self.assertEqual(self.sample(0, 0.5)[1], 0)
        self.assertLess(self.sample(0.04)[1], 0)
        self.assertLess(self.sample(0.05, 0.5)[1], 0)
        self.assertAlmostEqual(self.sample(0.06, 0.5, 0.4)[1], 0.4)
        self.assertEqual(self.sample(0.06, -0.3), (-0.3, 0.0))
        self.assertEqual(self.sample(0.06, 0.5)[1], 0)

    def test_pause_and_manual_handoff(self):
        self.start_node()
        self.sample(0, 0.5)
        self.assertGreater(self.sample(-0.05)[1], 0)
        self.node._on_paused(self.ros.Bool(data=True))
        self.assertEqual(self.sample(-0.05, 0.5), (0.0, 0.0))
        self.node._on_paused(self.ros.Bool(data=False))
        self.assertEqual(self.sample(-0.05)[1], 0)
        self.node._on_nav_active(self.ros.Bool(data=False))
        self.node.cmd_pub.publish.reset_mock()
        self.node.cmd_timer_callback()
        self.node.cmd_pub.publish.assert_not_called()

    def test_drop_feedback_on_stale_plan_or_bad_quaternion(self):
        self.start_node()
        self.sample(0, 0.5)
        self.assertLess(self.sample(0.05)[1], 0)
        self.node.pose.pose.pose.orientation.w = float('nan')
        self.node.cmd_timer_callback()
        self.assertEqual(self.node.prev_cmd.angular.z, 0)
        self.sample(0.05, 0.5)
        self.assertGreater(self.sample(0.01)[1], 0)
        self.sample(0.01)
        self.assertEqual(self.sample(0.01)[1], 0)
